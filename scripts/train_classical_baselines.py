"""Train and evaluate Phase 4 classical ML baselines strictly on EMNIST train/val partitions.

Official test data is intentionally never loaded or accessed by this script.
Model selection uses validation Macro F1 (with validation Accuracy as tie-breaker)
due to the 20.20x class imbalance documented in docs/DATA_EXPLORATION.md.
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from inkvision.config import ProjectConfig
from inkvision.exceptions import ArtifactError, DatasetNotReadyError
from inkvision.models.classical import (
    ClassicalExperimentConfig,
    assert_train_val_isolation,
    collect_software_environment,
    evaluate_model,
    hash_indices,
    load_class_mapping_records,
    load_classical_artifact,
    load_dataset_manifest_summary,
    predict_from_features,
    save_classical_artifact,
    train_classical_model,
    verify_artifact_roundtrip,
    write_run_outputs,
    write_summary_csv,
)
from inkvision.models.classical.visualization import (
    render_confusion_matrix_heatmap,
    render_group_and_error_chart,
    render_model_comparison_chart,
    render_weakest_and_confused_chart,
)
from inkvision.preprocessing.config import FLATTENED_FEATURES
from inkvision.preprocessing.dataset import (
    create_train_val_indices,
    iter_flattened_batches,
    load_memmap_split,
)
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.logging import configure_logging, get_logger


def build_default_experiments(
    *,
    seed: int,
    val_fraction: float,
    batch_size: int,
    epochs: int,
    include_rf: bool,
    rf_subset_size: int,
) -> list[ClassicalExperimentConfig]:
    """Return a concise, principled set of classical ML baseline configurations."""
    configs: list[ClassicalExperimentConfig] = [
        ClassicalExperimentConfig(
            run_id="dummy_majority",
            model_name="dummy_majority",
            hyperparameters={"strategy": "most_frequent"},
            scaler="none",
            val_fraction=val_fraction,
            seed=seed,
            batch_size=batch_size,
            epochs=1,
            notes="Majority-class lower-bound baseline on exact full training labels.",
        ),
        ClassicalExperimentConfig(
            run_id="logreg_sgd_a1e4",
            model_name="logreg_sgd",
            hyperparameters={
                "loss": "log_loss",
                "penalty": "l2",
                "alpha": 1e-4,
                "learning_rate": "optimal",
                "average": True,
                "n_jobs": 4,
            },
            scaler="none",
            val_fraction=val_fraction,
            seed=seed,
            batch_size=batch_size,
            epochs=epochs,
            notes="Streaming multinomial-OvR Logistic Regression (SGD, CSR, unit_scale [0, 1]).",
        ),
        ClassicalExperimentConfig(
            run_id="logreg_sgd_a1e5",
            model_name="logreg_sgd",
            hyperparameters={
                "loss": "log_loss",
                "penalty": "l2",
                "alpha": 1e-5,
                "learning_rate": "optimal",
                "average": True,
                "n_jobs": 4,
            },
            scaler="none",
            val_fraction=val_fraction,
            seed=seed,
            batch_size=batch_size,
            epochs=epochs,
            notes="Streaming Logistic Regression with lighter L2 regularization (CSR, unit_scale).",
        ),
        ClassicalExperimentConfig(
            run_id="logreg_sgd_std_a1e3",
            model_name="logreg_sgd",
            hyperparameters={
                "loss": "log_loss",
                "penalty": "l2",
                "alpha": 1e-3,
                "learning_rate": "optimal",
                "average": True,
                "n_jobs": 4,
            },
            scaler="standard",
            val_fraction=val_fraction,
            seed=seed,
            batch_size=batch_size,
            epochs=epochs,
            notes="Streaming Logistic Regression with train-only StandardScaler inside Pipeline.",
        ),
        ClassicalExperimentConfig(
            run_id="linear_svm_sgd_a1e4",
            model_name="linear_svm_sgd",
            hyperparameters={
                "loss": "hinge",
                "penalty": "l2",
                "alpha": 1e-4,
                "learning_rate": "optimal",
                "average": True,
                "n_jobs": 4,
            },
            scaler="none",
            val_fraction=val_fraction,
            seed=seed,
            batch_size=batch_size,
            epochs=epochs,
            notes="Streaming Linear SVM (hinge loss, SGD, CSR, unit_scale [0, 1]).",
        ),
        ClassicalExperimentConfig(
            run_id="linear_svm_sgd_a1e5",
            model_name="linear_svm_sgd",
            hyperparameters={
                "loss": "hinge",
                "penalty": "l2",
                "alpha": 1e-5,
                "learning_rate": "optimal",
                "average": True,
                "n_jobs": 4,
            },
            scaler="none",
            val_fraction=val_fraction,
            seed=seed,
            batch_size=batch_size,
            epochs=epochs,
            notes="Streaming Linear SVM with lighter L2 regularization (CSR, unit_scale).",
        ),
    ]
    if include_rf:
        configs.append(
            ClassicalExperimentConfig(
                run_id=f"random_forest_s{rf_subset_size // 1000}k",
                model_name="random_forest",
                hyperparameters={
                    "n_estimators": 80,
                    "max_depth": 24,
                    "min_samples_leaf": 2,
                    "max_features": "sqrt",
                    "n_jobs": 2,
                },
                scaler="none",
                val_fraction=val_fraction,
                seed=seed,
                batch_size=batch_size,
                epochs=1,
                train_subset_size=rf_subset_size,
                notes=(
                    f"Resource-bounded Random Forest on stratified {rf_subset_size:,}-sample "
                    "subset of official train; evaluated on full validation split."
                ),
            )
        )
    return configs


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase 4 classical ML baselines on EMNIST ByClass train/val splits."
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic random seed.")
    parser.add_argument(
        "--val-fraction",
        type=float,
        default=0.1,
        help="Validation fraction carved strictly from official train.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4096,
        help="Mini-batch size for streaming training and evaluation.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of epochs over training split for streaming SGD models.",
    )
    parser.add_argument(
        "--skip-rf",
        action="store_true",
        help="Skip Random Forest baseline.",
    )
    parser.add_argument(
        "--rf-subset-size",
        type=int,
        default=30000,
        help="Stratified train subset size for Random Forest (evaluated on full val).",
    )
    parser.add_argument(
        "--model-version",
        type=str,
        default="1.0.0",
        help="Model artifact version string recorded in metadata.",
    )
    parser.add_argument(
        "--overwrite-artifacts",
        action="store_true",
        help="Explicitly allow overwriting existing model artifacts.",
    )
    return parser


def _relative_or_str(path: Path, root: Path) -> str:
    try:
        return str(path.resolve().relative_to(root.resolve())).replace("\\", "/")
    except ValueError:
        return str(path.resolve())


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    configure_logging("INFO")
    logger = get_logger("scripts.train_classical_baselines")

    config = ProjectConfig.default()
    cache_dir = config.paths.data_interim / "emnist"
    manifest_path = config.paths.data_metadata / "emnist_manifest.json"
    mapping_path = config.paths.data_metadata / "class_mapping.json"
    exp_root = config.paths.artifacts / "experiments" / "classical"
    models_root = config.paths.artifacts / "models" / "classical"
    figures_dir = exp_root / "figures"

    if not manifest_path.is_file() or not mapping_path.is_file():
        raise DatasetNotReadyError(
            "Dataset metadata missing. Run Phase 2 validation before Phase 4 training."
        )

    manifest_summary = load_dataset_manifest_summary(manifest_path)
    if not manifest_summary.get("integrity_passed"):
        raise DatasetNotReadyError("EMNIST manifest integrity_passed is not True.")
    class_records = load_class_mapping_records(mapping_path)
    class_labels = np.array([int(rec["class_index"]) for rec in class_records], dtype=np.int64)
    software_env = collect_software_environment()
    preprocessor = ImagePreprocessor()

    # Load ONLY the official training partition; official test stays untouched.
    train_images, train_labels = load_memmap_split(cache_dir, "train")
    train_idx, val_idx = create_train_val_indices(
        train_labels,
        val_fraction=args.val_fraction,
        seed=args.seed,
    )
    assert_train_val_isolation(train_idx, val_idx, int(train_labels.shape[0]))
    split_metadata = {
        "source_partition": "official_train",
        "official_train_total": int(train_labels.shape[0]),
        "train_samples": int(train_idx.size),
        "val_samples": int(val_idx.size),
        "val_fraction": args.val_fraction,
        "strategy": "stratified (inkvision.preprocessing.dataset.create_train_val_indices)",
        "seed": args.seed,
        "train_indices_sha256": hash_indices(train_idx),
        "val_indices_sha256": hash_indices(val_idx),
        "official_test_accessed": False,
    }
    logger.info(
        "Prepared isolated split from official train (%d total): "
        "train=%d, val=%d (test untouched).",
        train_labels.shape[0],
        train_idx.size,
        val_idx.size,
    )

    experiments = build_default_experiments(
        seed=args.seed,
        val_fraction=args.val_fraction,
        batch_size=args.batch_size,
        epochs=args.epochs,
        include_rf=not args.skip_rf,
        rf_subset_size=args.rf_subset_size,
    )

    # Small fixed validation batch used solely for serialization round-trip consistency checks.
    roundtrip_idx = val_idx[: min(64, int(val_idx.size))]
    roundtrip_x, _ = next(
        iter_flattened_batches(
            train_images,
            train_labels,
            indices=roundtrip_idx,
            preprocessor=preprocessor,
            batch_size=int(roundtrip_idx.size),
        )
    )

    t_suite_start = time.perf_counter()
    summary_rows: list[dict[str, object]] = []
    run_payloads: dict[str, dict[str, Any]] = {}

    for exp_cfg in experiments:
        logger.info("=== Starting run: %s (%s) ===", exp_cfg.run_id, exp_cfg.model_name)
        train_result = train_classical_model(
            train_images,
            train_labels,
            config=exp_cfg,
            train_indices=train_idx,
            val_indices=val_idx,
            preprocessor=preprocessor,
            class_labels=class_labels,
        )

        t_eval0 = time.perf_counter()
        metrics, cm, _, _ = evaluate_model(
            train_result.pipeline,
            train_images,
            train_labels,
            class_records,
            indices=val_idx,
            preprocessor=preprocessor,
            batch_size=exp_cfg.batch_size,
            split_name="val",
            expected_features=FLATTENED_FEATURES,
        )
        eval_duration = round(time.perf_counter() - t_eval0, 4)

        artifact_dir = models_root / exp_cfg.run_id
        artifact_meta: dict[str, Any] = {
            "run_id": exp_cfg.run_id,
            "model_name": exp_cfg.model_name,
            "configuration": exp_cfg.to_dict(),
            "dataset_manifest": manifest_summary,
            "split": split_metadata,
            "feature_representation": {
                "type": "flattened_grayscale_pixels",
                "image_size": [28, 28],
                "num_features": FLATTENED_FEATURES,
                "dtype": "float32",
            },
            "preprocessing": preprocessor.metadata(),
            "class_mapping_source": "data/metadata/class_mapping.json",
            "train_samples_fitted": train_result.train_samples_fitted,
            "val_samples": train_result.val_samples,
            "train_duration_seconds": train_result.train_duration_seconds,
            "eval_duration_seconds": eval_duration,
            "validation_metrics_summary": {
                "accuracy": metrics["accuracy"],
                "macro_precision": metrics["macro_precision"],
                "macro_recall": metrics["macro_recall"],
                "macro_f1": metrics["macro_f1"],
                "weighted_f1": metrics["weighted_f1"],
            },
            "software_environment": software_env,
        }

        # Uncompressed joblib (compress=0) enables low-RAM mmap_mode='r' reload for large forests.
        save_compress = 0 if exp_cfg.model_name == "random_forest" else 3
        try:
            model_path, _ = save_classical_artifact(
                train_result.pipeline,
                artifact_dir,
                metadata=artifact_meta,
                model_version=args.model_version,
                expected_features=FLATTENED_FEATURES,
                num_classes=len(class_records),
                overwrite=args.overwrite_artifacts,
                compress=save_compress,
            )
        except ArtifactError:
            logger.error(
                "Artifact exists for %s; pass --overwrite-artifacts to replace.",
                exp_cfg.run_id,
            )
            raise

        if exp_cfg.model_name == "random_forest":
            # Free the in-memory forest before reloading via mmap_mode='r' to avoid OOM.
            preds_before = predict_from_features(
                train_result.pipeline, roundtrip_x, expected_features=FLATTENED_FEATURES
            )
            probs_before = np.asarray(train_result.pipeline.predict_proba(roundtrip_x))
            del train_result
            gc.collect()
            reloaded_rf = load_classical_artifact(
                artifact_dir,
                expected_features=FLATTENED_FEATURES,
                expected_num_classes=len(class_records),
                verify_checksum=True,
                mmap_mode="r",
            )
            preds_after = predict_from_features(
                reloaded_rf.pipeline, roundtrip_x, expected_features=FLATTENED_FEATURES
            )
            probs_after = np.asarray(reloaded_rf.pipeline.predict_proba(roundtrip_x))
            if not np.array_equal(preds_before, preds_after):
                raise ArtifactError(f"Round-trip prediction mismatch for {exp_cfg.run_id}.")
            max_diff = float(np.max(np.abs(probs_before - probs_after)))
            if max_diff > 1e-6:
                raise ArtifactError(f"Round-trip probability diff {max_diff} exceeded 1e-6.")
            roundtrip: dict[str, object] = {
                "samples_checked": int(roundtrip_x.shape[0]),
                "labels_identical": True,
                "score_method": "predict_proba",
                "max_score_abs_diff": max_diff,
                "checksum_verified": True,
                "mmap_mode": "r",
            }
            del reloaded_rf
            gc.collect()
            pipeline_for_cache = None
        else:
            roundtrip = verify_artifact_roundtrip(
                train_result.pipeline,
                artifact_dir,
                roundtrip_x,
                expected_features=FLATTENED_FEATURES,
                expected_num_classes=len(class_records),
            )
            pipeline_for_cache = train_result.pipeline
        model_size_bytes = model_path.stat().st_size

        rel_artifact = _relative_or_str(model_path, config.paths.root)
        record: dict[str, Any] = {
            "recorded_at_utc": datetime.now(UTC).isoformat(),
            "run_id": exp_cfg.run_id,
            "model_name": exp_cfg.model_name,
            "configuration": exp_cfg.to_dict(),
            "dataset_manifest": manifest_summary,
            "split": split_metadata,
            "feature_representation": artifact_meta["feature_representation"],
            "preprocessing": artifact_meta["preprocessing"],
            "random_seed": exp_cfg.seed,
            "epochs_completed": train_result.epochs_completed,
            "train_samples_total": train_result.train_samples_total,
            "train_samples_fitted": train_result.train_samples_fitted,
            "val_samples": train_result.val_samples,
            "train_duration_seconds": train_result.train_duration_seconds,
            "eval_duration_seconds": eval_duration,
            "peak_python_heap_mb": train_result.peak_python_heap_mb,
            "artifact_path": rel_artifact,
            "model_size_bytes": model_size_bytes,
            "roundtrip_check": roundtrip,
            "software_environment": software_env,
            "validation_metrics": {
                k: v for k, v in metrics.items() if k != "classification_report_text"
            },
        }
        write_run_outputs(exp_root / exp_cfg.run_id, record, metrics, cm)

        grp = metrics["group_metrics"]
        row: dict[str, object] = {
            "run_id": exp_cfg.run_id,
            "model_name": exp_cfg.model_name,
            "scaler": exp_cfg.scaler,
            "seed": exp_cfg.seed,
            "epochs_completed": train_result.epochs_completed,
            "train_samples_total": train_result.train_samples_total,
            "train_samples_fitted": train_result.train_samples_fitted,
            "val_samples": train_result.val_samples,
            "train_duration_seconds": train_result.train_duration_seconds,
            "peak_python_heap_mb": train_result.peak_python_heap_mb,
            "val_accuracy": metrics["accuracy"],
            "val_macro_precision": metrics["macro_precision"],
            "val_macro_recall": metrics["macro_recall"],
            "val_macro_f1": metrics["macro_f1"],
            "val_weighted_f1": metrics["weighted_f1"],
            "digit_accuracy": grp["digit"]["accuracy"],
            "uppercase_accuracy": grp["uppercase"]["accuracy"],
            "lowercase_accuracy": grp["lowercase"]["accuracy"],
            "artifact_path": rel_artifact,
            "model_size_bytes": model_size_bytes,
            "selected_best": False,
        }
        summary_rows.append(row)
        run_payloads[exp_cfg.run_id] = {
            "metrics": metrics,
            "confusion_matrix": cm,
            "pipeline": pipeline_for_cache,
            "artifact_meta": artifact_meta,
            "artifact_dir": artifact_dir,
        }

        logger.info(
            "[%s] val_acc=%.4f macro_f1=%.4f weighted_f1=%.4f | "
            "digit=%.4f upper=%.4f lower=%.4f | train=%.2fs eval=%.2fs size=%.2fMB",
            exp_cfg.run_id,
            metrics["accuracy"],
            metrics["macro_f1"],
            metrics["weighted_f1"],
            grp["digit"]["accuracy"],
            grp["uppercase"]["accuracy"],
            grp["lowercase"]["accuracy"],
            train_result.train_duration_seconds,
            eval_duration,
            model_size_bytes / (1024.0 * 1024.0),
        )

        # Free non-selected Random Forest pipeline immediately to protect host RAM.
        gc.collect()

    # Select best model strictly by validation Macro F1, breaking ties with validation Accuracy.
    best_row = max(
        summary_rows,
        key=lambda r: (float(r["val_macro_f1"]), float(r["val_accuracy"])),
    )
    best_run_id = str(best_row["run_id"])
    for row in summary_rows:
        row["selected_best"] = row["run_id"] == best_run_id

    # Sort summary CSV by descending Macro F1 for easy inspection.
    summary_rows_sorted = sorted(
        summary_rows,
        key=lambda r: (float(r["val_macro_f1"]), float(r["val_accuracy"])),
        reverse=True,
    )
    summary_csv = write_summary_csv(exp_root / "results_summary.csv", summary_rows_sorted)

    best_payload = run_payloads[best_run_id]
    best_metrics = best_payload["metrics"]
    best_cm = best_payload["confusion_matrix"]

    # Copy selected best artifact pointer metadata to artifacts/models/classical/best/
    best_dir = models_root / "best"
    best_source_dir: Path = best_payload["artifact_dir"]
    best_is_rf = best_payload["artifact_meta"]["model_name"] == "random_forest"
    best_mmap = "r" if best_is_rf else None
    if best_payload["pipeline"] is not None:
        best_pipeline = best_payload["pipeline"]
    else:
        best_pipeline = load_classical_artifact(best_source_dir, mmap_mode=best_mmap).pipeline

    best_meta = {
        **best_payload["artifact_meta"],
        "selected_from_run_id": best_run_id,
        "selection_criterion": "validation_macro_f1_then_accuracy",
    }
    save_classical_artifact(
        best_pipeline,
        best_dir,
        metadata=best_meta,
        model_version=args.model_version,
        expected_features=FLATTENED_FEATURES,
        num_classes=len(class_records),
        overwrite=args.overwrite_artifacts,
        compress=0 if best_is_rf else 3,
    )
    if best_is_rf:
        preds_before = predict_from_features(
            best_pipeline, roundtrip_x, expected_features=FLATTENED_FEATURES
        )
        del best_pipeline
        gc.collect()
        reloaded_best = load_classical_artifact(
            best_dir,
            expected_features=FLATTENED_FEATURES,
            expected_num_classes=len(class_records),
            verify_checksum=True,
            mmap_mode="r",
        )
        preds_after = predict_from_features(
            reloaded_best.pipeline, roundtrip_x, expected_features=FLATTENED_FEATURES
        )
        if not np.array_equal(preds_before, preds_after):
            raise ArtifactError("Best artifact round-trip prediction mismatch.")
        best_roundtrip: dict[str, object] = {
            "samples_checked": int(roundtrip_x.shape[0]),
            "labels_identical": True,
            "score_method": "predict_proba",
            "checksum_verified": True,
            "mmap_mode": "r",
        }
    else:
        best_roundtrip = verify_artifact_roundtrip(
            best_pipeline,
            best_dir,
            roundtrip_x,
            expected_features=FLATTENED_FEATURES,
            expected_num_classes=len(class_records),
        )

    # Generate 4 meaningful diagnostic visualizations.
    figures_dir.mkdir(parents=True, exist_ok=True)
    fig_paths = {
        "model_comparison": render_model_comparison_chart(
            summary_rows_sorted, figures_dir / "model_comparison.png"
        ),
        "confusion_matrix_best": render_confusion_matrix_heatmap(
            best_cm,
            class_records,
            f"Validation Confusion Matrix — {best_run_id}",
            figures_dir / "confusion_matrix_best.png",
        ),
        "group_and_error_breakdown": render_group_and_error_chart(
            summary_rows_sorted,
            best_metrics,
            best_run_id,
            figures_dir / "group_and_error_breakdown.png",
        ),
        "weakest_classes_and_pairs": render_weakest_and_confused_chart(
            best_metrics,
            best_run_id,
            figures_dir / "weakest_classes_and_pairs.png",
        ),
    }

    suite_summary: dict[str, Any] = {
        "completed_at_utc": datetime.now(UTC).isoformat(),
        "total_duration_seconds": round(time.perf_counter() - t_suite_start, 2),
        "selection_criterion": "validation_macro_f1_then_accuracy",
        "selected_best_run_id": best_run_id,
        "selected_best_artifact_dir": _relative_or_str(best_dir, config.paths.root),
        "selected_best_roundtrip_check": best_roundtrip,
        "split": split_metadata,
        "dataset_manifest": manifest_summary,
        "preprocessing": preprocessor.metadata(),
        "software_environment": software_env,
        "results": summary_rows_sorted,
        "best_error_analysis": {
            "group_metrics": best_metrics["group_metrics"],
            "error_breakdown": best_metrics["error_breakdown"],
            "weakest_classes": best_metrics["weakest_classes"],
            "strongest_classes": best_metrics["strongest_classes"],
            "top_confused_pairs": best_metrics["top_confused_pairs"],
        },
        "figures": {k: _relative_or_str(v, config.paths.root) for k, v in fig_paths.items()},
    }
    suite_json = exp_root / "suite_summary.json"
    suite_json.write_text(json.dumps(suite_summary, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "Best validation model: %s (macro_f1=%.4f, acc=%.4f). Summary: %s, %s",
        best_run_id,
        float(best_row["val_macro_f1"]),
        float(best_row["val_accuracy"]),
        summary_csv,
        suite_json,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
