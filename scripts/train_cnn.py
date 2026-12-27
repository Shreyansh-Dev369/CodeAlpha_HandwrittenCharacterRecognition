"""Train and validate InkVisionCNN strictly on EMNIST ByClass train/val partitions.

Official test data is intentionally never loaded or accessed by this script.
Checkpoint selection uses validation Macro F1 (or val_loss when configured).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch

from inkvision.config import ProjectConfig
from inkvision.exceptions import ArtifactError, DatasetNotReadyError
from inkvision.models.classical import (
    assert_train_val_isolation,
    collect_software_environment,
    load_class_mapping_records,
    load_classical_artifact,
    load_dataset_manifest_summary,
    write_run_outputs,
)
from inkvision.models.classical.visualization import (
    render_confusion_matrix_heatmap,
    render_weakest_and_confused_chart,
)
from inkvision.models.cnn import (
    BEST_CHECKPOINT_FILENAME,
    MODEL_METADATA_FILENAME,
    CNNArchitectureConfig,
    CNNTrainingConfig,
    benchmark_cnn_latency,
    load_cnn_for_inference,
    train_cnn_model,
)
from inkvision.models.cnn.visualization import (
    render_cnn_vs_classical_chart,
    render_training_curves_chart,
)
from inkvision.preprocessing.config import AugmentationConfig
from inkvision.preprocessing.dataset import create_train_val_indices, load_memmap_split
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.logging import configure_logging, get_logger


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train and validate InkVisionCNN on EMNIST ByClass train/val splits."
    )
    parser.add_argument("--run-id", type=str, default="cnn_base_ce", help="Experiment run ID.")
    parser.add_argument("--epochs", type=int, default=6, help="Maximum training epochs.")
    parser.add_argument("--batch-size", type=int, default=256, help="Training batch size.")
    parser.add_argument("--eval-batch-size", type=int, default=512, help="Validation batch size.")
    parser.add_argument("--lr", type=float, default=1e-3, help="Initial learning rate.")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="AdamW/SGD weight decay.")
    parser.add_argument(
        "--optimizer",
        type=str,
        default="adamw",
        choices=("adamw", "adam", "sgd"),
    )
    parser.add_argument(
        "--scheduler",
        type=str,
        default="cosine",
        choices=("cosine", "plateau", "none"),
    )
    parser.add_argument(
        "--channels",
        type=int,
        nargs=3,
        default=[32, 64, 96],
        metavar=("C1", "C2", "C3"),
        help="Channel widths for the 3 conv stages.",
    )
    parser.add_argument(
        "--convs-per-stage",
        type=int,
        nargs=3,
        default=[1, 1, 1],
        metavar=("D1", "D2", "D3"),
        help="Number of 3x3 conv layers in each stage (1..3).",
    )
    parser.add_argument("--head-dim", type=int, default=192, help="Hidden FC layer dimension.")
    parser.add_argument("--dropout-conv", type=float, default=0.10, help="Conv stage Dropout2d.")
    parser.add_argument("--dropout-head", type=float, default=0.30, help="Head Dropout.")
    parser.add_argument(
        "--class-weight-power",
        type=float,
        default=0.0,
        help="Inverse-frequency exponent (0.0=unweighted, 0.35=mild balancing).",
    )
    parser.add_argument(
        "--label-smoothing", type=float, default=0.0, help="Cross-entropy smoothing."
    )
    parser.add_argument("--augment", action="store_true", help="Enable safe training augmentation.")
    parser.add_argument("--max-rotation-deg", type=float, default=6.0)
    parser.add_argument("--max-translate-frac", type=float, default=0.06)
    parser.add_argument("--scale-min", type=float, default=0.94)
    parser.add_argument("--scale-max", type=float, default=1.06)
    parser.add_argument("--patience", type=int, default=2, help="Early stopping patience (epochs).")
    parser.add_argument(
        "--monitor",
        type=str,
        default="macro_f1",
        choices=("macro_f1", "val_loss"),
        help="Validation metric used for early stopping and checkpoint selection.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument("--val-fraction", type=float, default=0.1)
    parser.add_argument("--device", type=str, default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--threads", type=int, default=8, help="PyTorch CPU intra-op thread count.")
    parser.add_argument(
        "--train-subset-size",
        type=int,
        default=None,
        help="Optional stratified subset of official train (default: use all 628,142).",
    )
    parser.add_argument("--use-amp", action="store_true", help="Enable CUDA AMP if supported.")
    parser.add_argument("--resume", action="store_true", help="Resume from last_checkpoint.pt.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow overwriting an existing completed checkpoint.",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="1.0.0",
        help="Model version string stored in checkpoint and metadata.",
    )
    parser.add_argument("--notes", type=str, default="", help="Short experiment description.")
    return parser


def _relative_or_str(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def _benchmark_classical_latency(
    artifact_dir: Path,
    flat_batch: np.ndarray,
    *,
    mmap_mode: str | None = None,
    repeats: int = 10,
) -> dict[str, float] | None:
    if not (artifact_dir / "model.joblib").is_file():
        return None
    art = load_classical_artifact(artifact_dir, verify_checksum=False, mmap_mode=mmap_mode)
    pipe = art.pipeline
    single = flat_batch[:1]
    # Warmup
    _ = pipe.predict(single)
    _ = pipe.predict(flat_batch)

    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = pipe.predict(single)
    single_ms = ((time.perf_counter() - t0) * 1000.0) / repeats

    t1 = time.perf_counter()
    for _ in range(repeats):
        _ = pipe.predict(flat_batch)
    batch_ms = ((time.perf_counter() - t1) * 1000.0) / repeats
    return {
        "batch_size": int(flat_batch.shape[0]),
        "single_image_ms": round(single_ms, 4),
        "batch_total_ms": round(batch_ms, 4),
        "batch_per_sample_ms": round(batch_ms / max(1, int(flat_batch.shape[0])), 4),
    }


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    logger = get_logger("scripts.train_cnn")

    config = ProjectConfig.default()
    cache_dir = config.paths.data_interim / "emnist"
    manifest_path = config.paths.data_metadata / "emnist_manifest.json"
    mapping_path = config.paths.data_metadata / "class_mapping.json"
    model_dir = config.paths.artifacts / "models" / "cnn" / args.run_id
    exp_dir = config.paths.artifacts / "experiments" / "cnn" / args.run_id
    figures_dir = exp_dir / "figures"

    if not manifest_path.is_file() or not mapping_path.is_file():
        raise DatasetNotReadyError(
            "Dataset metadata missing. Run Phase 2 validation before Phase 5 CNN training."
        )
    manifest_summary = load_dataset_manifest_summary(manifest_path)
    if not manifest_summary.get("integrity_passed"):
        raise DatasetNotReadyError("EMNIST manifest integrity_passed is not True.")

    if (
        not args.resume
        and not args.overwrite
        and (model_dir / BEST_CHECKPOINT_FILENAME).is_file()
        and (model_dir / MODEL_METADATA_FILENAME).is_file()
    ):
        logger.info(
            "Valid checkpoint already exists at %s; skipping retrain "
            "(pass --overwrite or --resume to continue).",
            model_dir,
        )
        return 0

    class_records = load_class_mapping_records(mapping_path)
    software_env = collect_software_environment()
    software_env["packages"]["torch"] = str(torch.__version__)  # type: ignore[index]
    preprocessor = ImagePreprocessor()

    # Load ONLY the official training partition; official test stays untouched.
    train_images, train_labels = load_memmap_split(cache_dir, "train")
    train_idx, val_idx = create_train_val_indices(
        train_labels,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    assert_train_val_isolation(train_idx, val_idx, int(train_labels.shape[0]))
    logger.info(
        "Loaded official train only (%d total): train=%d, val=%d (official test untouched).",
        train_labels.shape[0],
        train_idx.size,
        val_idx.size,
    )

    arch_cfg = CNNArchitectureConfig(
        in_channels=1,
        num_classes=len(class_records),
        image_size=(28, 28),
        channels=(int(args.channels[0]), int(args.channels[1]), int(args.channels[2])),
        convs_per_stage=(
            int(args.convs_per_stage[0]),
            int(args.convs_per_stage[1]),
            int(args.convs_per_stage[2]),
        ),
        head_dim=args.head_dim,
        dropout_conv=args.dropout_conv,
        dropout_head=args.dropout_head,
        use_batch_norm=True,
    )
    aug_cfg = AugmentationConfig(
        enabled=bool(args.augment),
        max_rotation_deg=args.max_rotation_deg,
        max_translate_frac=args.max_translate_frac,
        scale_range=(args.scale_min, args.scale_max),
        gaussian_noise_std=0.0,
    )
    train_cfg = CNNTrainingConfig(
        run_id=args.run_id,
        seed=args.seed,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        eval_batch_size=args.eval_batch_size,
        epochs=args.epochs,
        learning_rate=args.lr,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        class_weight_power=args.class_weight_power,
        label_smoothing=args.label_smoothing,
        early_stopping_patience=args.patience,
        early_stopping_metric=args.monitor,
        use_amp=bool(args.use_amp),
        device=args.device,
        num_threads=args.threads,
        train_subset_size=args.train_subset_size,
        augmentation=aug_cfg,
        notes=args.notes,
    )

    result = train_cnn_model(
        train_images,
        train_labels,
        class_records,
        arch_config=arch_cfg,
        train_config=train_cfg,
        model_dir=model_dir,
        exp_dir=exp_dir,
        train_indices=train_idx,
        val_indices=val_idx,
        preprocessor=preprocessor,
        dataset_manifest=manifest_summary,
        software_environment=software_env,
        model_version=args.model_version,
        resume=args.resume,
        overwrite=args.overwrite,
    )

    # Verify reload & prediction consistency on a fixed 64-sample validation batch.
    sample_idx = val_idx[:64]
    sample_np = preprocessor.preprocess_batch(
        np.asarray(train_images[sample_idx]), apply_orientation=False, flatten=False
    )
    sample_tensor = torch.from_numpy(sample_np)
    reloaded_model, reloaded_payload = load_cnn_for_inference(
        model_dir, device="cpu", expected_num_classes=len(class_records), verify_checksum=True
    )
    with torch.no_grad():
        logits_before = result.model.cpu()(sample_tensor)
        logits_after = reloaded_model(sample_tensor)
    max_logit_diff = float(torch.max(torch.abs(logits_before - logits_after)).item())
    # Allow small float32 kernel-order delta when training used channels_last vs NCHW reload.
    if max_logit_diff > 1e-4:
        raise ArtifactError(f"CNN reload logit mismatch: max_abs_diff={max_logit_diff}.")

    latency = benchmark_cnn_latency(
        reloaded_model, sample_tensor, device="cpu", warmup=5, repeats=20
    )
    logger.info(
        "[%s] Reload verified (max_logit_diff=%.2e). CPU latency: single=%.3fms, "
        "batch64=%.3fms/sample.",
        args.run_id,
        max_logit_diff,
        latency["single_image_ms"],
        latency["batch_per_sample_ms"],
    )

    # Optional comparison against Phase 4 classical models if present.
    classical_summary_path = (
        config.paths.artifacts / "experiments" / "classical" / "suite_summary.json"
    )
    comparison_rows: list[dict[str, object]] = [
        {
            "label": args.run_id,
            "subtitle": (
                f"CNN · {reloaded_payload['total_params'] // 1000}k params · "
                f"{result.best_checkpoint_path.stat().st_size / 1_000_000:.2f} MB"
            ),
            "val_accuracy": result.best_val_metrics["accuracy"],
            "val_macro_f1": result.best_val_metrics["macro_f1"],
            "val_weighted_f1": result.best_val_metrics["weighted_f1"],
            "selected_best": True,
        }
    ]
    classical_latencies: dict[str, object] = {}
    if classical_summary_path.is_file():
        cls_suite = json.loads(classical_summary_path.read_text(encoding="utf-8"))
        flat_sample = preprocessor.flatten_batch(sample_np)
        for cls_run_id in ("random_forest_s30k", "linear_svm_sgd_a1e5", "logreg_sgd_a1e4"):
            match = next((r for r in cls_suite["results"] if r["run_id"] == cls_run_id), None)
            if match is None:
                continue
            comparison_rows.append(
                {
                    "label": cls_run_id,
                    "subtitle": (
                        f"Classical · n={int(match['train_samples_fitted']):,} · "
                        f"{float(match['model_size_bytes']) / 1_000_000:.2f} MB"
                    ),
                    "val_accuracy": match["val_accuracy"],
                    "val_macro_f1": match["val_macro_f1"],
                    "val_weighted_f1": match["val_weighted_f1"],
                    "selected_best": False,
                }
            )
            c_dir = config.paths.artifacts / "models" / "classical" / cls_run_id
            mmap_mode = "r" if cls_run_id == "random_forest_s30k" else None
            c_lat = _benchmark_classical_latency(
                c_dir, flat_sample, mmap_mode=mmap_mode, repeats=5 if mmap_mode else 20
            )
            if c_lat is not None:
                classical_latencies[cls_run_id] = c_lat

    # Write machine-readable experiment record, report, per-class CSV, and confusion matrix.
    ckpt_size = result.best_checkpoint_path.stat().st_size
    record: dict[str, Any] = {
        "recorded_at_utc": datetime.now(UTC).isoformat(),
        "run_id": args.run_id,
        "model_name": "InkVisionCNN",
        "arch_config": arch_cfg.to_dict(),
        "train_config": train_cfg.to_dict(),
        "total_params": int(reloaded_payload["total_params"]),
        "trainable_params": int(reloaded_payload["trainable_params"]),
        "dataset_manifest": manifest_summary,
        "split": result.split_metadata,
        "preprocessing": preprocessor.metadata(),
        "device": result.device_info,
        "epochs_completed": len(result.history),
        "best_epoch": result.best_epoch,
        "best_metric_name": result.best_metric_name,
        "best_metric_value": result.best_metric_value,
        "total_duration_seconds": result.total_duration_seconds,
        "checkpoint_path": _relative_or_str(result.best_checkpoint_path, config.paths.root),
        "checkpoint_size_bytes": ckpt_size,
        "reload_check": {
            "samples_checked": 64,
            "max_logit_abs_diff": max_logit_diff,
            "checksum_verified": True,
        },
        "inference_latency_cpu": {
            args.run_id: latency,
            **classical_latencies,
        },
        "software_environment": software_env,
        "validation_metrics": {
            k: v for k, v in result.best_val_metrics.items() if k != "classification_report_text"
        },
    }
    write_run_outputs(exp_dir, record, result.best_val_metrics, result.best_confusion_matrix)

    # Render charts (reusing Phase 4 confusion matrix and error-analysis renderers).
    figures_dir.mkdir(parents=True, exist_ok=True)
    render_training_curves_chart(
        result.history,
        f"InkVisionCNN Training History — {args.run_id}",
        figures_dir / "training_curves.png",
    )
    render_confusion_matrix_heatmap(
        result.best_confusion_matrix,
        class_records,
        f"Validation Confusion Matrix — {args.run_id} (ep {result.best_epoch})",
        figures_dir / "confusion_matrix_best.png",
    )
    render_weakest_and_confused_chart(
        result.best_val_metrics,
        args.run_id,
        figures_dir / "weakest_classes_and_pairs.png",
    )
    if len(comparison_rows) > 1:
        render_cnn_vs_classical_chart(
            comparison_rows,
            figures_dir / "cnn_vs_classical.png",
        )

    grp = result.best_val_metrics["group_metrics"]
    logger.info(
        "[%s] DONE in %.1fs | best_ep=%d | val_loss=%.4f val_acc=%.4f macro_f1=%.4f "
        "weighted_f1=%.4f | digit=%.4f upper=%.4f lower=%.4f | ckpt=%.2fMB",
        args.run_id,
        result.total_duration_seconds,
        result.best_epoch,
        result.best_val_metrics["val_loss"],
        result.best_val_metrics["accuracy"],
        result.best_val_metrics["macro_f1"],
        result.best_val_metrics["weighted_f1"],
        grp["digit"]["accuracy"],
        grp["uppercase"]["accuracy"],
        grp["lowercase"]["accuracy"],
        ckpt_size / (1024.0 * 1024.0),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
