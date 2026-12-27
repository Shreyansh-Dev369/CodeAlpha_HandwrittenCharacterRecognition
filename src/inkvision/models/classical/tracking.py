"""Machine-readable experiment tracking for classical ML baseline runs."""

from __future__ import annotations

import csv
import importlib.metadata
import json
import os
import platform
import sys
from pathlib import Path
from typing import Any

import numpy as np

from inkvision.exceptions import DatasetNotReadyError

SUMMARY_CSV_FIELDS: tuple[str, ...] = (
    "run_id",
    "model_name",
    "scaler",
    "seed",
    "epochs_completed",
    "train_samples_total",
    "train_samples_fitted",
    "val_samples",
    "train_duration_seconds",
    "peak_python_heap_mb",
    "val_accuracy",
    "val_macro_precision",
    "val_macro_recall",
    "val_macro_f1",
    "val_weighted_f1",
    "digit_accuracy",
    "uppercase_accuracy",
    "lowercase_accuracy",
    "artifact_path",
    "model_size_bytes",
    "selected_best",
)


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_software_environment() -> dict[str, object]:
    """Capture Python, OS, CPU count, and core ML dependency versions for reproducibility."""
    return {
        "python_version": sys.version.split()[0],
        "python_implementation": platform.python_implementation(),
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_logical_count": os.cpu_count(),
        "packages": {
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "scikit-learn": _package_version("scikit-learn"),
            "joblib": _package_version("joblib"),
            "pandas": _package_version("pandas"),
            "pillow": _package_version("pillow"),
        },
        "blas_thread_env": {
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
            "MKL_NUM_THREADS": os.environ.get("MKL_NUM_THREADS"),
        },
    }


def load_dataset_manifest_summary(manifest_path: Path) -> dict[str, object]:
    """Load concise version/hash/count provenance from ``data/metadata/emnist_manifest.json``."""
    resolved = Path(manifest_path)
    if not resolved.is_file():
        raise DatasetNotReadyError(f"EMNIST manifest not found: {resolved}")
    manifest = json.loads(resolved.read_text(encoding="utf-8"))
    return {
        "dataset": manifest.get("dataset"),
        "archive_last_modified": manifest.get("archive_last_modified"),
        "archive_sha256": manifest.get("archive_hashes", {}).get("sha256"),
        "archive_md5": manifest.get("archive_hashes", {}).get("md5"),
        "orientation_operation": manifest.get("orientation", {}).get("numpy_operation"),
        "totals": manifest.get("totals"),
        "integrity_passed": manifest.get("integrity_passed"),
    }


def write_run_outputs(
    run_dir: Path,
    record: dict[str, Any],
    metrics: dict[str, Any],
    confusion_matrix: np.ndarray,
) -> dict[str, Path]:
    """Persist JSON record, classification report, per-class CSV, and confusion matrix array."""
    out = Path(run_dir)
    out.mkdir(parents=True, exist_ok=True)

    record_path = out / "experiment_record.json"
    record_path.write_text(json.dumps(record, indent=2) + "\n", encoding="utf-8")

    report_path = out / "classification_report.txt"
    report_path.write_text(str(metrics["classification_report_text"]) + "\n", encoding="utf-8")

    per_class_path = out / "per_class_metrics.csv"
    with per_class_path.open("w", encoding="utf-8", newline="") as handle:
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
        for row in metrics["per_class"]:
            writer.writerow(row)

    cm_path = out / "confusion_matrix.npy"
    np.save(cm_path, np.asarray(confusion_matrix, dtype=np.int64))

    return {
        "experiment_record": record_path,
        "classification_report": report_path,
        "per_class_metrics": per_class_path,
        "confusion_matrix": cm_path,
    }


def write_summary_csv(csv_path: Path, rows: list[dict[str, object]]) -> Path:
    """Write a clean comparison CSV covering all evaluated classical ML runs."""
    target = Path(csv_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(SUMMARY_CSV_FIELDS))
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field) for field in SUMMARY_CSV_FIELDS})
    return target
