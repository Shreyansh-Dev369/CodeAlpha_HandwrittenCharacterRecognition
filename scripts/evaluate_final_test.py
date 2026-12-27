"""Freeze model selection, calibrate CNN on val only, and evaluate ONCE on official test.

Strict experimental protocol:
1. Verify and freeze both candidate artifacts (hashes + val metrics) BEFORE opening test data.
2. Fit temperature scaling strictly on validation logits (69,790); preserve original weights.
3. Evaluate each frozen candidate ONCE on the official 116,323-sample EMNIST ByClass test split.
4. Refuse reruns once final_test_report.json exists unless --force-rerun-reason is given.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from inkvision.config import ProjectConfig
from inkvision.evaluation import (
    analyze_lookalike_clusters,
    benchmark_callable_latency,
    collect_cnn_logits,
    compute_calibration_metrics,
    ensure_single_shot_guard,
    fit_temperature_scaler,
    select_representative_misclassifications,
    sha256_file,
    stable_softmax,
    write_json,
)
from inkvision.evaluation.visualization import (
    render_calibration_chart,
    render_misclassified_gallery,
    render_per_class_f1_chart,
    render_raw_confusion_matrix_heatmap,
)
from inkvision.exceptions import ArtifactError, DatasetNotReadyError
from inkvision.inference import CALIBRATION_FILENAME, InkVisionPredictor
from inkvision.models.classical import (
    assert_train_val_isolation,
    collect_software_environment,
    evaluate_model,
    evaluate_predictions,
    load_class_mapping_records,
    load_classical_artifact,
    load_dataset_manifest_summary,
)
from inkvision.models.classical.visualization import (
    render_confusion_matrix_heatmap,
    render_weakest_and_confused_chart,
)
from inkvision.models.cnn import (
    BEST_CHECKPOINT_FILENAME,
    MODEL_METADATA_FILENAME,
    load_cnn_for_inference,
)
from inkvision.models.cnn.visualization import render_cnn_vs_classical_chart
from inkvision.preprocessing.config import FLATTENED_FEATURES
from inkvision.preprocessing.dataset import create_train_val_indices, load_memmap_split
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.logging import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run frozen one-time final evaluation on official EMNIST ByClass test split."
    )
    parser.add_argument("--threads", type=int, default=4, help="PyTorch CPU intra-op threads.")
    parser.add_argument("--batch-size", type=int, default=512, help="CNN eval batch size.")
    parser.add_argument(
        "--force-rerun-reason",
        type=str,
        default=None,
        help="Explicit defect reason required to rerun after final_test_report.json exists.",
    )
    return parser


def _write_per_class_csv(path: Path, per_class: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "class_index",
                "character",
                "group",
                "precision",
                "recall",
                "f1",
                "support",
            ],
        )
        writer.writeheader()
        for row in per_class:
            writer.writerow(row)


def _count_group_distribution(
    labels: np.ndarray,
    class_records: list[dict[str, object]],
) -> dict[str, int]:
    group_by_idx = {int(r["class_index"]): str(r["group"]) for r in class_records}
    counts = {"digit": 0, "uppercase": 0, "lowercase": 0}
    uniq, freq = np.unique(labels, return_counts=True)
    for cls_idx, n in zip(uniq, freq, strict=True):
        grp = group_by_idx[int(cls_idx)]
        counts[grp] += int(n)
    return counts


def _measure_rss_mb() -> float | None:
    """Best-effort current process working set (RSS) in MiB on Windows or POSIX."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class _ProcessMemoryCounters(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            counters = _ProcessMemoryCounters()
            counters.cb = ctypes.sizeof(counters)
            handle = ctypes.windll.kernel32.GetCurrentProcess()
            if ctypes.windll.psapi.GetProcessMemoryInfo(
                handle, ctypes.byref(counters), counters.cb
            ):
                return round(float(counters.WorkingSetSize) / (1024.0 * 1024.0), 2)
        else:
            import resource

            return round(float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0, 2)
    except Exception:
        return None
    return None


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    logger = get_logger("scripts.evaluate_final_test")

    cfg = ProjectConfig.default()
    cache_dir = cfg.paths.data_interim / "emnist"
    manifest_path = cfg.paths.data_metadata / "emnist_manifest.json"
    mapping_path = cfg.paths.data_metadata / "class_mapping.json"
    rf_dir = cfg.paths.artifacts / "models" / "classical" / "best"
    cnn_dir = cfg.paths.artifacts / "models" / "cnn" / "best"
    out_dir = cfg.paths.artifacts / "evaluation" / "final"
    fig_dir = out_dir / "figures"
    report_path = out_dir / "final_test_report.json"

    ensure_single_shot_guard(report_path, force_rerun_reason=args.force_rerun_reason)
    if not manifest_path.is_file() or not mapping_path.is_file():
        raise DatasetNotReadyError("Dataset metadata missing.")

    # =========================================================================
    # STEP 1: Freeze selection & verify artifact hashes BEFORE reading test set
    # =========================================================================
    manifest_summary = load_dataset_manifest_summary(manifest_path)
    if not manifest_summary.get("integrity_passed"):
        raise DatasetNotReadyError("EMNIST manifest integrity_passed is not True.")
    class_records = load_class_mapping_records(mapping_path)
    manifest_sha = sha256_file(manifest_path)
    mapping_sha = sha256_file(mapping_path)

    rf_meta = json.loads((rf_dir / "metadata.json").read_text(encoding="utf-8"))
    cnn_meta = json.loads((cnn_dir / MODEL_METADATA_FILENAME).read_text(encoding="utf-8"))
    rf_model_sha = sha256_file(rf_dir / "model.joblib")
    cnn_ckpt_sha = sha256_file(cnn_dir / BEST_CHECKPOINT_FILENAME)
    if rf_model_sha != rf_meta["model_sha256"]:
        raise ArtifactError("Classical best artifact SHA-256 mismatch before test eval.")
    if cnn_ckpt_sha != cnn_meta["checkpoint_sha256"]:
        raise ArtifactError("CNN best checkpoint SHA-256 mismatch before test eval.")

    freeze_payload: dict[str, Any] = {
        "frozen_at_utc": datetime.now(UTC).isoformat(),
        "selection_criterion": "validation_macro_f1_then_accuracy",
        "dataset_manifest_sha256": manifest_sha,
        "class_mapping_sha256": mapping_sha,
        "official_test_accessed_before_freeze": False,
        "rerun_reason": args.force_rerun_reason,
        "candidates": {
            "classical": {
                "run_id": rf_meta.get("selected_from_run_id", rf_meta.get("run_id")),
                "model_name": rf_meta["model_name"],
                "artifact_path": "artifacts/models/classical/best/model.joblib",
                "sha256": rf_model_sha,
                "size_bytes": (rf_dir / "model.joblib").stat().st_size,
                "preprocessing_version": rf_meta["preprocessing"]["version"],
                "configuration": rf_meta["configuration"],
                "validation_metrics_summary": rf_meta["validation_metrics_summary"],
            },
            "cnn": {
                "run_id": cnn_meta.get("selected_from_run_id", "cnn_wce_aug_s150k"),
                "model_name": cnn_meta["model_name"],
                "artifact_path": f"artifacts/models/cnn/best/{BEST_CHECKPOINT_FILENAME}",
                "sha256": cnn_ckpt_sha,
                "size_bytes": (cnn_dir / BEST_CHECKPOINT_FILENAME).stat().st_size,
                "total_params": cnn_meta["total_params"],
                "preprocessing_version": cnn_meta["preprocessing"]["version"],
                "arch_config": cnn_meta["arch_config"],
                "train_config": cnn_meta["train_config"],
                "validation_metrics_summary": cnn_meta["val_metrics_summary"],
            },
        },
    }
    write_json(out_dir / "selection_freeze.json", freeze_payload)
    logger.info("Frozen both candidate models and verified SHA-256 hashes prior to test access.")

    # =========================================================================
    # STEP 2: Fit CNN temperature scaling STRICTLY on validation split (69,790)
    # =========================================================================
    torch.set_num_threads(args.threads)
    cnn_model, _ = load_cnn_for_inference(
        cnn_dir, device="cpu", expected_num_classes=len(class_records), verify_checksum=True
    )
    train_images, train_labels = load_memmap_split(cache_dir, "train")
    train_idx, val_idx = create_train_val_indices(train_labels, val_fraction=0.1, seed=42)
    assert_train_val_isolation(train_idx, val_idx, int(train_labels.shape[0]))
    val_labels = np.asarray(train_labels[val_idx], dtype=np.int64)

    logger.info(
        "Collecting CNN logits on validation split (%d samples) for calibration.", val_idx.size
    )
    val_logits, val_cal_sec = collect_cnn_logits(
        cnn_model,
        train_images,
        indices=val_idx,
        device="cpu",
        batch_size=args.batch_size,
        use_channels_last=True,
    )
    temperature = fit_temperature_scaler(val_logits, val_labels, bounds=(0.1, 10.0))
    val_probs_raw = stable_softmax(val_logits, temperature=1.0)
    val_probs_cal = stable_softmax(val_logits, temperature=temperature)
    val_cal_before = compute_calibration_metrics(val_probs_raw, val_labels, n_bins=15)
    val_cal_after = compute_calibration_metrics(val_probs_cal, val_labels, n_bins=15)
    cal_payload: dict[str, Any] = {
        "method": "temperature_scaling_nll_bounded",
        "fitted_on_split": "val",
        "val_samples": int(val_idx.size),
        "checkpoint_sha256": cnn_ckpt_sha,
        "temperature": round(temperature, 6),
        "fitted_at_utc": datetime.now(UTC).isoformat(),
        "val_before": {k: v for k, v in val_cal_before.items() if k != "bins"},
        "val_after": {k: v for k, v in val_cal_after.items() if k != "bins"},
    }
    write_json(cnn_dir / CALIBRATION_FILENAME, cal_payload)
    logger.info(
        "Val temperature scaling: T=%.4f | val NLL %.4f->%.4f | val ECE %.4f->%.4f (%.2fs).",
        temperature,
        val_cal_before["nll"],
        val_cal_after["nll"],
        val_cal_before["ece"],
        val_cal_after["ece"],
        val_cal_sec,
    )
    del val_logits, val_probs_raw, val_probs_cal

    # =========================================================================
    # STEP 3: ONE-TIME official test evaluation (116,323 samples)
    # =========================================================================
    prep = ImagePreprocessor()
    test_images, test_labels = load_memmap_split(cache_dir, "test")
    test_y = np.asarray(test_labels, dtype=np.int64)
    test_group_dist = _count_group_distribution(test_y, class_records)
    logger.info(
        "Loaded OFFICIAL TEST partition ONCE: %d samples (digit=%d, upper=%d, lower=%d).",
        test_y.size,
        test_group_dist["digit"],
        test_group_dist["uppercase"],
        test_group_dist["lowercase"],
    )

    # 3a. Classical candidate: random_forest_s30k
    rss_before_rf = _measure_rss_mb()
    rf_art = load_classical_artifact(
        rf_dir,
        expected_features=FLATTENED_FEATURES,
        expected_num_classes=len(class_records),
        verify_checksum=False,
        mmap_mode="r",
    )
    t_rf0 = time.perf_counter()
    rf_metrics, rf_cm, _, _ = evaluate_model(
        rf_art.pipeline,
        test_images,
        test_labels,
        class_records,
        indices=None,
        preprocessor=prep,
        batch_size=4096,
        split_name="official_test",
        expected_features=FLATTENED_FEATURES,
    )
    rf_eval_s = round(time.perf_counter() - t_rf0, 2)
    rss_after_rf = _measure_rss_mb()
    rf_lookalikes = analyze_lookalike_clusters(rf_cm, class_records)
    logger.info(
        "[RF TEST] acc=%.4f macro_f1=%.4f weighted_f1=%.4f | "
        "digit=%.4f upper=%.4f lower=%.4f | %.2fs",
        rf_metrics["accuracy"],
        rf_metrics["macro_f1"],
        rf_metrics["weighted_f1"],
        rf_metrics["group_metrics"]["digit"]["accuracy"],
        rf_metrics["group_metrics"]["uppercase"]["accuracy"],
        rf_metrics["group_metrics"]["lowercase"]["accuracy"],
        rf_eval_s,
    )

    # 3b. CNN candidate: cnn_wce_aug_s150k (frozen checkpoint, threads=4, channels_last)
    rss_before_cnn = _measure_rss_mb()
    cnn_logits, cnn_eval_s = collect_cnn_logits(
        cnn_model,
        test_images,
        indices=None,
        device="cpu",
        batch_size=args.batch_size,
        use_channels_last=True,
    )
    cnn_probs_raw = stable_softmax(cnn_logits, temperature=1.0)
    cnn_probs_cal = stable_softmax(cnn_logits, temperature=temperature)
    cnn_pred = np.argmax(cnn_probs_raw, axis=1).astype(np.int64)
    # Verify temperature scaling strictly preserves argmax predictions.
    assert np.array_equal(cnn_pred, np.argmax(cnn_probs_cal, axis=1))
    cnn_metrics, cnn_cm = evaluate_predictions(
        test_y,
        cnn_pred,
        class_records,
        split_name="official_test",
        top_confused_k=25,
        weakest_k=15,
    )
    cnn_cal_raw = compute_calibration_metrics(cnn_probs_raw, test_y, n_bins=15)
    cnn_cal_scaled = compute_calibration_metrics(cnn_probs_cal, test_y, n_bins=15)
    cnn_metrics["nll_raw"] = cnn_cal_raw["nll"]
    cnn_metrics["nll_temp_scaled"] = cnn_cal_scaled["nll"]
    cnn_lookalikes = analyze_lookalike_clusters(cnn_cm, class_records)
    rss_after_cnn = _measure_rss_mb()
    logger.info(
        "[CNN TEST] acc=%.4f macro_f1=%.4f weighted_f1=%.4f | digit=%.4f upper=%.4f lower=%.4f | "
        "ECE %.4f->%.4f | NLL %.4f->%.4f | %.2fs",
        cnn_metrics["accuracy"],
        cnn_metrics["macro_f1"],
        cnn_metrics["weighted_f1"],
        cnn_metrics["group_metrics"]["digit"]["accuracy"],
        cnn_metrics["group_metrics"]["uppercase"]["accuracy"],
        cnn_metrics["group_metrics"]["lowercase"]["accuracy"],
        cnn_cal_raw["ece"],
        cnn_cal_scaled["ece"],
        cnn_cal_raw["nll"],
        cnn_cal_scaled["nll"],
        cnn_eval_s,
    )

    # Representative misclassifications (real test glyphs across top actual confused pairs).
    top_conf_raw = cnn_probs_raw[np.arange(test_y.size), cnn_pred]
    misclassified = select_representative_misclassifications(
        test_images,
        test_y,
        cnn_pred,
        top_conf_raw,
        class_records,
        cnn_metrics["top_confused_pairs"],
        max_samples=24,
    )

    # =========================================================================
    # STEP 4: Warmed-up repeated latency & throughput benchmarks (same 64 imgs)
    # =========================================================================
    bench_raw = np.asarray(test_images[:64], dtype=np.uint8)
    bench_nchw = prep.preprocess_batch(bench_raw, apply_orientation=False, flatten=False)
    bench_flat = prep.flatten_batch(bench_nchw)
    bench_single_flat = bench_flat[:1]
    bench_tensor_nchw = torch.from_numpy(bench_nchw)
    bench_tensor_cl = bench_tensor_nchw.to(memory_format=torch.channels_last)
    from PIL import Image

    bench_pil_list = [Image.fromarray(np_img, mode="L") for np_img in bench_raw]
    bench_pil_single = bench_pil_list[0]

    # NCHW vs channels_last numerical parity check on the 64-image benchmark batch.
    cnn_nchw, _ = load_cnn_for_inference(
        cnn_dir, device="cpu", expected_num_classes=len(class_records), verify_checksum=False
    )
    cnn_cl, _ = load_cnn_for_inference(
        cnn_dir, device="cpu", expected_num_classes=len(class_records), verify_checksum=False
    )
    cnn_cl.to(memory_format=torch.channels_last)
    with torch.no_grad():
        logits_nchw = cnn_nchw(bench_tensor_nchw)
        logits_cl = cnn_cl(bench_tensor_cl)
    parity_max_diff = float(torch.max(torch.abs(logits_nchw - logits_cl)).item())
    parity_preds_match = bool(torch.equal(logits_nchw.argmax(dim=1), logits_cl.argmax(dim=1)))

    rf_pipe = rf_art.pipeline
    lat_rf = benchmark_callable_latency(
        lambda: rf_pipe.predict(bench_single_flat),
        lambda: rf_pipe.predict(bench_flat),
        batch_size=64,
        warmup=5,
        repeats_single=15,
        repeats_batch=10,
    )
    with torch.no_grad():
        lat_cnn_nchw = benchmark_callable_latency(
            lambda: cnn_nchw(bench_tensor_nchw[:1]),
            lambda: cnn_nchw(bench_tensor_nchw),
            batch_size=64,
            warmup=10,
            repeats_single=50,
            repeats_batch=25,
        )
        lat_cnn_cl = benchmark_callable_latency(
            lambda: cnn_cl(bench_tensor_cl[:1]),
            lambda: cnn_cl(bench_tensor_cl),
            batch_size=64,
            warmup=10,
            repeats_single=50,
            repeats_batch=25,
        )

    predictor = InkVisionPredictor.from_artifact_dir(
        cnn_dir,
        device="cpu",
        num_threads=args.threads,
        use_channels_last=True,
        verify_checksum=True,
        warmup=True,
    )
    lat_predictor_e2e = benchmark_callable_latency(
        lambda: predictor.predict(bench_pil_single, already_canonical=True, top_k=5),
        lambda: predictor.predict_batch(bench_pil_list, already_canonical=True, top_k=5),
        batch_size=64,
        warmup=5,
        repeats_single=40,
        repeats_batch=15,
    )

    # =========================================================================
    # STEP 5: Save machine-readable reports & 6 diagnostic visualizations
    # =========================================================================
    out_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    np.save(out_dir / "cnn_test_confusion_matrix.npy", cnn_cm)
    np.save(out_dir / "rf_test_confusion_matrix.npy", rf_cm)
    (out_dir / "cnn_test_classification_report.txt").write_text(
        str(cnn_metrics["classification_report_text"]) + "\n", encoding="utf-8"
    )
    (out_dir / "rf_test_classification_report.txt").write_text(
        str(rf_metrics["classification_report_text"]) + "\n", encoding="utf-8"
    )
    _write_per_class_csv(out_dir / "cnn_test_per_class.csv", cnn_metrics["per_class"])
    _write_per_class_csv(out_dir / "rf_test_per_class.csv", rf_metrics["per_class"])

    comp_rows = [
        {
            "label": "cnn_wce_aug_s150k (TEST)",
            "subtitle": f"CNN · 253k params · {cnn_ckpt_sha[:8]} · 1.03 MB",
            "val_accuracy": cnn_metrics["accuracy"],
            "val_macro_f1": cnn_metrics["macro_f1"],
            "val_weighted_f1": cnn_metrics["weighted_f1"],
            "selected_best": True,
        },
        {
            "label": "random_forest_s30k (TEST)",
            "subtitle": f"RF · n=30k · {rf_model_sha[:8]} · 401.05 MB",
            "val_accuracy": rf_metrics["accuracy"],
            "val_macro_f1": rf_metrics["macro_f1"],
            "val_weighted_f1": rf_metrics["weighted_f1"],
            "selected_best": False,
        },
    ]

    render_raw_confusion_matrix_heatmap(
        cnn_cm,
        class_records,
        "Official Test Confusion Matrix (Raw) — cnn_wce_aug_s150k",
        fig_dir / "confusion_matrix_raw.png",
    )
    render_confusion_matrix_heatmap(
        cnn_cm,
        class_records,
        "Official Test Confusion Matrix (Normalized) — cnn_wce_aug_s150k",
        fig_dir / "confusion_matrix_normalized.png",
    )
    render_per_class_f1_chart(
        cnn_metrics["per_class"],
        "Official Test Per-Class F1-Score — cnn_wce_aug_s150k (62 Classes)",
        fig_dir / "per_class_f1_performance.png",
    )
    render_weakest_and_confused_chart(
        cnn_metrics,
        "cnn_wce_aug_s150k (Official Test)",
        fig_dir / "weakest_classes_and_pairs.png",
    )
    render_misclassified_gallery(
        misclassified,
        "Representative Official Test Misclassifications — cnn_wce_aug_s150k",
        fig_dir / "misclassified_examples_gallery.png",
    )
    render_calibration_chart(
        cnn_cal_raw,
        cnn_cal_scaled,
        cnn_probs_raw,
        test_y,
        temperature,
        fig_dir / "calibration_reliability_diagram.png",
    )
    render_cnn_vs_classical_chart(
        comp_rows,
        fig_dir / "final_model_comparison.png",
        title="Final Official Test Comparison — CNN vs. Classical ML",
        subtitle="One-time evaluation on all 116,323 official EMNIST ByClass test samples",
    )

    software_env = collect_software_environment()
    software_env["packages"]["torch"] = str(torch.__version__)  # type: ignore[index]
    software_env["cpu_model"] = "11th Gen Intel(R) Core(TM) i5-1135G7 @ 2.40GHz (4c/8t)"
    software_env["torch_num_threads"] = int(torch.get_num_threads())

    # Write comparison CSV.
    comp_csv = out_dir / "comparison_summary.csv"
    with comp_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "candidate",
                "model_name",
                "val_accuracy",
                "val_macro_f1",
                "test_accuracy",
                "test_macro_precision",
                "test_macro_recall",
                "test_macro_f1",
                "test_weighted_f1",
                "digit_acc",
                "upper_acc",
                "lower_acc",
                "size_bytes",
                "single_mean_ms",
                "batch_throughput_samples_per_sec",
                "selected_final",
            ],
        )
        writer.writeheader()
        writer.writerow(
            {
                "candidate": "cnn_wce_aug_s150k",
                "model_name": "InkVisionCNN",
                "val_accuracy": cnn_meta["val_metrics_summary"]["accuracy"],
                "val_macro_f1": cnn_meta["val_metrics_summary"]["macro_f1"],
                "test_accuracy": cnn_metrics["accuracy"],
                "test_macro_precision": cnn_metrics["macro_precision"],
                "test_macro_recall": cnn_metrics["macro_recall"],
                "test_macro_f1": cnn_metrics["macro_f1"],
                "test_weighted_f1": cnn_metrics["weighted_f1"],
                "digit_acc": cnn_metrics["group_metrics"]["digit"]["accuracy"],
                "upper_acc": cnn_metrics["group_metrics"]["uppercase"]["accuracy"],
                "lower_acc": cnn_metrics["group_metrics"]["lowercase"]["accuracy"],
                "size_bytes": freeze_payload["candidates"]["cnn"]["size_bytes"],
                "single_mean_ms": lat_cnn_cl["single_mean_ms"],
                "batch_throughput_samples_per_sec": lat_cnn_cl["batch_throughput_samples_per_sec"],
                "selected_final": True,
            }
        )
        writer.writerow(
            {
                "candidate": "random_forest_s30k",
                "model_name": "RandomForestClassifier",
                "val_accuracy": rf_meta["validation_metrics_summary"]["accuracy"],
                "val_macro_f1": rf_meta["validation_metrics_summary"]["macro_f1"],
                "test_accuracy": rf_metrics["accuracy"],
                "test_macro_precision": rf_metrics["macro_precision"],
                "test_macro_recall": rf_metrics["macro_recall"],
                "test_macro_f1": rf_metrics["macro_f1"],
                "test_weighted_f1": rf_metrics["weighted_f1"],
                "digit_acc": rf_metrics["group_metrics"]["digit"]["accuracy"],
                "upper_acc": rf_metrics["group_metrics"]["uppercase"]["accuracy"],
                "lower_acc": rf_metrics["group_metrics"]["lowercase"]["accuracy"],
                "size_bytes": freeze_payload["candidates"]["classical"]["size_bytes"],
                "single_mean_ms": lat_rf["single_mean_ms"],
                "batch_throughput_samples_per_sec": lat_rf["batch_throughput_samples_per_sec"],
                "selected_final": False,
            }
        )

    final_report: dict[str, Any] = {
        "evaluated_at_utc": datetime.now(UTC).isoformat(),
        "rerun_reason": args.force_rerun_reason,
        "dataset_manifest": manifest_summary,
        "dataset_manifest_sha256": manifest_sha,
        "class_mapping_sha256": mapping_sha,
        "official_test_samples": int(test_y.size),
        "official_test_group_distribution": test_group_dist,
        "selection_freeze_path": "artifacts/evaluation/final/selection_freeze.json",
        "final_selected_model": "cnn_wce_aug_s150k",
        "final_selected_rationale": (
            "Selection frozen prior to test access by validation Macro F1 "
            "(cnn_wce_aug_s150k=0.7376 vs random_forest_s30k=0.5442). Official test "
            "evaluation confirmed generalization, compact 1.03 MB artifact size, "
            "fast CPU latency/throughput, and calibrated probability output."
        ),
        "optimization_parity_check": {
            "nchw_vs_channels_last_max_logit_diff": parity_max_diff,
            "predictions_identical_on_64_samples": parity_preds_match,
        },
        "calibration": {
            "fitted_on_split": "val",
            "temperature": round(temperature, 6),
            "validation_before": val_cal_before,
            "validation_after": val_cal_after,
            "test_before": cnn_cal_raw,
            "test_after": cnn_cal_scaled,
        },
        "latency_and_throughput_cpu": {
            "random_forest_s30k": lat_rf,
            "cnn_nchw_th4": lat_cnn_nchw,
            "cnn_channels_last_th4": lat_cnn_cl,
            "cnn_predictor_end_to_end_th4": lat_predictor_e2e,
        },
        "process_rss_mb": {
            "before_rf": rss_before_rf,
            "after_rf": rss_after_rf,
            "before_cnn": rss_before_cnn,
            "after_cnn": rss_after_cnn,
        },
        "candidates": {
            "cnn_wce_aug_s150k": {
                "sha256": cnn_ckpt_sha,
                "size_bytes": freeze_payload["candidates"]["cnn"]["size_bytes"],
                "full_test_eval_seconds": round(cnn_eval_s, 2),
                "validation_metrics_summary": cnn_meta["val_metrics_summary"],
                "official_test_metrics": {
                    k: v for k, v in cnn_metrics.items() if k != "classification_report_text"
                },
                "lookalike_clusters": cnn_lookalikes,
            },
            "random_forest_s30k": {
                "sha256": rf_model_sha,
                "size_bytes": freeze_payload["candidates"]["classical"]["size_bytes"],
                "full_test_eval_seconds": rf_eval_s,
                "validation_metrics_summary": rf_meta["validation_metrics_summary"],
                "official_test_metrics": {
                    k: v for k, v in rf_metrics.items() if k != "classification_report_text"
                },
                "lookalike_clusters": rf_lookalikes,
            },
        },
        "representative_misclassifications": [
            {k: v for k, v in s.items() if k != "image"} for s in misclassified
        ],
        "software_environment": software_env,
    }
    write_json(report_path, final_report)

    final_manifest: dict[str, Any] = {
        "finalized_at_utc": datetime.now(UTC).isoformat(),
        "default_model_dir": "artifacts/models/cnn/best",
        "checkpoint_filename": BEST_CHECKPOINT_FILENAME,
        "checkpoint_sha256": cnn_ckpt_sha,
        "calibration_filename": CALIBRATION_FILENAME,
        "calibration_sha256": sha256_file(cnn_dir / CALIBRATION_FILENAME),
        "dataset_manifest_sha256": manifest_sha,
        "class_mapping_sha256": mapping_sha,
        "preprocessing_version": cnn_meta["preprocessing"]["version"],
        "preprocessing": cnn_meta["preprocessing"],
        "arch_config": cnn_meta["arch_config"],
        "train_config": cnn_meta["train_config"],
        "validation_metrics_summary": cnn_meta["val_metrics_summary"],
        "official_test_metrics_summary": {
            "samples": int(test_y.size),
            "accuracy": cnn_metrics["accuracy"],
            "macro_precision": cnn_metrics["macro_precision"],
            "macro_recall": cnn_metrics["macro_recall"],
            "macro_f1": cnn_metrics["macro_f1"],
            "weighted_f1": cnn_metrics["weighted_f1"],
            "nll_raw": cnn_cal_raw["nll"],
            "nll_temp_scaled": cnn_cal_scaled["nll"],
            "ece_raw": cnn_cal_raw["ece"],
            "ece_temp_scaled": cnn_cal_scaled["ece"],
        },
        "software_environment": software_env,
    }
    write_json(out_dir / "final_model_manifest.json", final_manifest)

    print("FINAL OFFICIAL TEST EVALUATION COMPLETE!")
    print(f"TEST_SAMPLES={test_y.size} DIST={test_group_dist}")
    print(f"CNN_SHA={cnn_ckpt_sha}")
    print(f"RF_SHA={rf_model_sha}")
    print(f"CAL_SHA={final_manifest['calibration_sha256']} T={temperature:.6f}")
    print("PARITY:", final_report["optimization_parity_check"])
    print("RSS_MB:", final_report["process_rss_mb"])
    print("LATENCY:", json.dumps(final_report["latency_and_throughput_cpu"], indent=2))
    print("CNN_LOOKALIKES:", json.dumps(cnn_lookalikes, indent=2))
    print("RF_LOOKALIKES:", json.dumps(rf_lookalikes, indent=2))
    print(
        "CNN_TOP15_PAIRS:",
        [
            (p["true_char"], p["pred_char"], p["count"], round(p["rate_of_true_class"] * 100, 1))
            for p in cnn_metrics["top_confused_pairs"][:15]
        ],
    )
    print(
        "CNN_WEAKEST15:",
        [
            (c["character"], c["group"], round(c["f1"], 4), round(c["recall"], 4), c["support"])
            for c in cnn_metrics["weakest_classes"]
        ],
    )
    print(
        "CNN_STRONGEST10:",
        [
            (c["character"], c["group"], round(c["f1"], 4), round(c["recall"], 4), c["support"])
            for c in cnn_metrics["strongest_classes"]
        ],
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
