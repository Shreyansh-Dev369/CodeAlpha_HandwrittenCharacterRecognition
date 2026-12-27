"""Application configuration, upload limits, and verified reference metadata."""

from __future__ import annotations

import csv
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from inkvision.inference import DEFAULT_MODEL_RELATIVE_DIR
from inkvision.utils.paths import get_project_root

APP_TITLE = "InkVision"
APP_SUBTITLE = "Handwritten Character Recognition Lab"
APP_TAGLINE = (
    "Single-character optical recognition powered by a calibrated PyTorch CNN "
    "trained on EMNIST ByClass (62 classes: 0-9, A-Z, a-z)."
)
APP_PAGE_ICON = "I"

# Supported upload constraints (kept strictly in memory; no persistent storage).
SUPPORTED_UPLOAD_EXTENSIONS: tuple[str, ...] = ("png", "jpg", "jpeg")
SUPPORTED_PIL_FORMATS: frozenset[str] = frozenset({"PNG", "JPEG"})
MAX_UPLOAD_BYTES = 5 * 1024 * 1024  # 5 MiB
MAX_IMAGE_PIXELS = 4096 * 4096  # Guard against decompression bombs
MAX_DISPLAY_EDGE_PX = 420
MAX_CANVAS_DATA_URL_CHARS = 8 * 1024 * 1024  # Generous bound for 560x560 PNG data URL

DEFAULT_TOP_K = 5
LOW_CONFIDENCE_THRESHOLD = 0.55

# Phase 6 verified evaluation constants used as read-only display metadata when
# git-ignored artifact JSON/CSV reports are not present in a clean checkout.
VERIFIED_FINAL_MODEL_METRICS: dict[str, Any] = {
    "run_id": "cnn_wce_aug_s150k",
    "model_name": "InkVisionCNN",
    "model_version": "1.0.0",
    "preprocessing_version": "1.0.0",
    "total_params": 252_638,
    "artifact_size_bytes": 1_031_221,
    "checkpoint_sha256": "1fcff701c3d542ad551846d68d958ffe2e38eea4da0ee60be19cdcfcadc008a9",
    "calibration_sha256": "3f97b68f8474fdf72edc65754acea614e69f13cc1d58f093e70c10f03cbf06cd",
    "temperature": 0.995929,
    "train_subset_samples": 150_000,
    "train_pool_samples": 628_142,
    "val_samples": 69_790,
    "test_samples": 116_323,
    "epochs": 5,
    "val_accuracy": 0.860152,
    "val_macro_f1": 0.737559,
    "val_weighted_f1": 0.848463,
    "test_accuracy": 0.860724,
    "test_macro_precision": 0.764509,
    "test_macro_recall": 0.735814,
    "test_macro_f1": 0.733466,
    "test_weighted_f1": 0.848977,
    "test_ece_raw": 0.014298,
    "test_ece_calibrated": 0.013891,
    "test_nll_calibrated": 0.378444,
    "digit_accuracy": 0.943869,
    "upper_accuracy": 0.831143,
    "lower_accuracy": 0.717026,
    "single_model_ms": 0.61,
    "end_to_end_single_ms": 0.72,
    "batch64_throughput_img_s": 7712.2,
    "end_to_end_throughput_img_s": 5578.1,
    "classical_comparison": {
        "run_id": "random_forest_s30k",
        "model_name": "RandomForestClassifier",
        "test_accuracy": 0.755861,
        "test_macro_f1": 0.543100,
        "test_weighted_f1": 0.726593,
        "size_bytes": 401_054_834,
        "single_mean_ms": 13.73,
    },
    "lookalike_stats": (
        {"cluster": "1 / I / l", "confusions": 3782, "note": "l->1 (58.3%), I->1 (44.7%)"},
        {"cluster": "0 / O / o", "confusions": 3303, "note": "O->0 (49.4%), o->0 (50.9%)"},
        {"cluster": "5 / S / s", "confusions": 910, "note": "s->S (89.7%), 5->S (5.9%)"},
        {"cluster": "2 / Z / z", "confusions": 456, "note": "z->Z (34.1%), z->2 (14.2%)"},
    ),
}

DATASET_INFO: dict[str, Any] = {
    "name": "EMNIST ByClass",
    "official_page": "https://www.nist.gov/itl/products-and-services/emnist-dataset",
    "source_collection": "NIST Special Database 19",
    "citation": (
        "Cohen, G., Afshar, S., Tapson, J., & van Schaik, A. (2017). "
        "EMNIST: an extension of MNIST to handwritten letters. arXiv:1702.05373."
    ),
    "arxiv_url": "https://arxiv.org/abs/1702.05373",
    "train_samples": 697_932,
    "test_samples": 116_323,
    "total_samples": 814_255,
    "num_classes": 62,
    "digits_count": 10,
    "uppercase_count": 26,
    "lowercase_count": 26,
    "imbalance_ratio": 20.20,
    "majority_class": "1",
    "minority_class": "j",
    "orientation_transform": "np.swapaxes(image, -2, -1)",
    "licensing_note": (
        "Derived from U.S. government (NIST) data subject to 17 U.S.C. § 105 "
        "(public domain within the United States) and distributed AS IS without warranty. "
        "Downstream users remain responsible for verifying compliance in their jurisdiction."
    ),
}


@dataclass(frozen=True)
class EvaluationSnapshot:
    """Verified evaluation summary loaded from local final reports or Phase 6 record."""

    source_label: str
    metrics: dict[str, Any]
    comparison_rows: tuple[dict[str, str], ...]


def resolve_model_dir(explicit_dir: str | Path | None = None) -> Path:
    """Resolve the model artifact directory without committing secrets or paths.

    Priority:
    1. Explicit argument (used by tests or programmatic callers).
    2. ``INKVISION_MODEL_DIR`` environment variable.
    3. Repository default ``artifacts/models/cnn/best``.
    """
    if explicit_dir is not None and str(explicit_dir).strip():
        return Path(explicit_dir).expanduser().resolve()
    env_override = os.environ.get("INKVISION_MODEL_DIR", "").strip()
    if env_override:
        return Path(env_override).expanduser().resolve()
    return (get_project_root() / DEFAULT_MODEL_RELATIVE_DIR).resolve()


def load_evaluation_snapshot(root: Path | None = None) -> EvaluationSnapshot:
    """Load final Phase 6 evaluation metadata from local artifacts when available."""
    repo_root = get_project_root() if root is None else Path(root).resolve()
    final_dir = repo_root / "artifacts" / "evaluation" / "final"
    manifest_path = final_dir / "final_model_manifest.json"
    comparison_path = final_dir / "comparison_summary.csv"

    metrics = dict(VERIFIED_FINAL_MODEL_METRICS)
    source_label = "Phase 6 documented record (docs/FINAL_EVALUATION.md)"

    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            test_summary = manifest.get("official_test_metrics_summary", {})
            val_summary = manifest.get("validation_metrics_summary", {})
            if test_summary:
                metrics.update(
                    {
                        "model_version": str(
                            manifest.get("model_version", metrics["model_version"])
                        ),
                        "preprocessing_version": str(
                            manifest.get("preprocessing_version", metrics["preprocessing_version"])
                        ),
                        "checkpoint_sha256": str(
                            manifest.get("checkpoint_sha256", metrics["checkpoint_sha256"])
                        ),
                        "calibration_sha256": str(
                            manifest.get("calibration_sha256", metrics["calibration_sha256"])
                        ),
                        "test_samples": int(test_summary.get("samples", metrics["test_samples"])),
                        "test_accuracy": float(
                            test_summary.get("accuracy", metrics["test_accuracy"])
                        ),
                        "test_macro_precision": float(
                            test_summary.get("macro_precision", metrics["test_macro_precision"])
                        ),
                        "test_macro_recall": float(
                            test_summary.get("macro_recall", metrics["test_macro_recall"])
                        ),
                        "test_macro_f1": float(
                            test_summary.get("macro_f1", metrics["test_macro_f1"])
                        ),
                        "test_weighted_f1": float(
                            test_summary.get("weighted_f1", metrics["test_weighted_f1"])
                        ),
                        "test_ece_raw": float(test_summary.get("ece_raw", metrics["test_ece_raw"])),
                        "test_ece_calibrated": float(
                            test_summary.get("ece_temp_scaled", metrics["test_ece_calibrated"])
                        ),
                        "test_nll_calibrated": float(
                            test_summary.get("nll_temp_scaled", metrics["test_nll_calibrated"])
                        ),
                    }
                )
            if val_summary:
                metrics.update(
                    {
                        "val_accuracy": float(val_summary.get("accuracy", metrics["val_accuracy"])),
                        "val_macro_f1": float(val_summary.get("macro_f1", metrics["val_macro_f1"])),
                        "val_weighted_f1": float(
                            val_summary.get("weighted_f1", metrics["val_weighted_f1"])
                        ),
                    }
                )
            source_label = "Local evaluation manifest (artifacts/evaluation/final/)"
        except (OSError, json.JSONDecodeError, ValueError, TypeError):
            pass

    comparison_rows: list[dict[str, str]] = []
    if comparison_path.is_file():
        try:
            with comparison_path.open("r", encoding="utf-8", newline="") as handle:
                reader = csv.DictReader(handle)
                comparison_rows = [dict(row) for row in reader]
        except OSError:
            comparison_rows = []

    if not comparison_rows:
        comp = VERIFIED_FINAL_MODEL_METRICS["classical_comparison"]
        comparison_rows = [
            {
                "candidate": str(metrics["run_id"]),
                "model_name": str(metrics["model_name"]),
                "test_accuracy": f"{metrics['test_accuracy']:.6f}",
                "test_macro_f1": f"{metrics['test_macro_f1']:.6f}",
                "test_weighted_f1": f"{metrics['test_weighted_f1']:.6f}",
                "size_bytes": str(metrics["artifact_size_bytes"]),
                "single_mean_ms": f"{metrics['single_model_ms']:.2f}",
                "selected_final": "True",
            },
            {
                "candidate": str(comp["run_id"]),
                "model_name": str(comp["model_name"]),
                "test_accuracy": f"{comp['test_accuracy']:.6f}",
                "test_macro_f1": f"{comp['test_macro_f1']:.6f}",
                "test_weighted_f1": f"{comp['test_weighted_f1']:.6f}",
                "size_bytes": str(comp["size_bytes"]),
                "single_mean_ms": f"{comp['single_mean_ms']:.2f}",
                "selected_final": "False",
            },
        ]

    return EvaluationSnapshot(
        source_label=source_label,
        metrics=metrics,
        comparison_rows=tuple(comparison_rows),
    )


def format_bytes(num_bytes: int | None) -> str:
    """Format byte counts concisely using decimal SI units matching project reports."""
    if num_bytes is None or num_bytes < 0:
        return "Unavailable"
    if num_bytes < 1000:
        return f"{num_bytes} B"
    if num_bytes < 1_000_000:
        return f"{num_bytes / 1000:.1f} KB"
    return f"{num_bytes / 1_000_000:.2f} MB"
