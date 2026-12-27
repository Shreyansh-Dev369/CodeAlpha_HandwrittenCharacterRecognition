"""Atomic model serialization, validation, and integrity checking for classical ML."""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from inkvision.config import NUM_CLASSES
from inkvision.exceptions import ArtifactError
from inkvision.models.classical.models import get_pipeline_expected_features
from inkvision.models.classical.prediction import predict_from_features
from inkvision.preprocessing.config import FLATTENED_FEATURES

ARTIFACT_SCHEMA_VERSION = "1.0.0"
MODEL_FILENAME = "model.joblib"
METADATA_FILENAME = "metadata.json"


@dataclass
class ClassicalModelArtifact:
    """Loaded classical ML pipeline together with its validated provenance metadata."""

    pipeline: Any
    metadata: dict[str, Any]
    artifact_dir: Path

    @property
    def expected_features(self) -> int:
        return int(self.metadata["expected_features"])

    @property
    def num_classes(self) -> int:
        return int(self.metadata["num_classes"])

    @property
    def model_name(self) -> str:
        return str(self.metadata["model_name"])

    @property
    def model_version(self) -> str:
        return str(self.metadata["model_version"])


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp_path = path.with_suffix(f"{path.suffix}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)


def save_classical_artifact(
    pipeline: Any,
    artifact_dir: Path,
    *,
    metadata: dict[str, Any],
    model_version: str = "1.0.0",
    expected_features: int = FLATTENED_FEATURES,
    num_classes: int = NUM_CLASSES,
    overwrite: bool = False,
    compress: int = 3,
) -> tuple[Path, Path]:
    """Persist a fitted classical pipeline and companion metadata atomically.

    Refuses to overwrite an existing artifact directory containing ``model.joblib`` or
    ``metadata.json`` unless ``overwrite=True`` is explicitly passed.
    """
    import joblib

    if not hasattr(pipeline, "predict"):
        raise ArtifactError("Pipeline object must implement a predict() method.")
    if not model_version.strip():
        raise ArtifactError("model_version must be a non-empty string.")
    if expected_features <= 0 or num_classes < 2:
        raise ArtifactError(
            f"Invalid artifact dimensions: expected_features={expected_features}, "
            f"num_classes={num_classes}."
        )

    pipeline_features = get_pipeline_expected_features(pipeline)
    if pipeline_features is not None and pipeline_features != expected_features:
        raise ArtifactError(
            f"Pipeline n_features_in_ ({pipeline_features}) does not match "
            f"expected_features ({expected_features})."
        )

    target_dir = Path(artifact_dir)
    model_path = target_dir / MODEL_FILENAME
    meta_path = target_dir / METADATA_FILENAME

    if not overwrite and (model_path.exists() or meta_path.exists()):
        raise ArtifactError(
            f"Artifact already exists in {target_dir}. Refusing to overwrite without "
            "overwrite=True."
        )

    target_dir.mkdir(parents=True, exist_ok=True)
    tmp_model = model_path.with_suffix(".joblib.tmp")
    try:
        joblib.dump(pipeline, tmp_model, compress=compress)
        os.replace(tmp_model, model_path)
    except Exception as exc:
        if tmp_model.exists():
            tmp_model.unlink(missing_ok=True)
        raise ArtifactError(f"Failed to serialize classical model to {model_path}: {exc}") from exc

    checksum = _sha256_file(model_path)
    full_meta: dict[str, Any] = {
        **metadata,
        "schema_version": ARTIFACT_SCHEMA_VERSION,
        "model_version": model_version,
        "model_filename": MODEL_FILENAME,
        "model_size_bytes": model_path.stat().st_size,
        "model_sha256": checksum,
        "compression_level": int(compress),
        "expected_features": int(expected_features),
        "num_classes": int(num_classes),
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    _atomic_write_json(meta_path, full_meta)
    return model_path, meta_path


def load_classical_artifact(
    artifact_dir: Path,
    *,
    expected_features: int | None = None,
    expected_num_classes: int | None = None,
    verify_checksum: bool = True,
    mmap_mode: str | None = None,
) -> ClassicalModelArtifact:
    """Load and validate a saved classical ML artifact and its metadata."""
    import joblib

    target_dir = Path(artifact_dir)
    model_path = target_dir / MODEL_FILENAME
    meta_path = target_dir / METADATA_FILENAME

    if not target_dir.is_dir():
        raise ArtifactError(f"Artifact directory does not exist: {target_dir}")
    if not model_path.is_file():
        raise ArtifactError(f"Missing model artifact file: {model_path}")
    if not meta_path.is_file():
        raise ArtifactError(f"Missing artifact metadata file: {meta_path}")

    try:
        metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Corrupt artifact metadata JSON at {meta_path}: {exc}") from exc

    if not isinstance(metadata, dict):
        raise ArtifactError(f"Artifact metadata at {meta_path} must be a JSON object.")

    required_keys = (
        "schema_version",
        "model_version",
        "model_name",
        "model_sha256",
        "expected_features",
        "num_classes",
        "preprocessing",
    )
    missing = [key for key in required_keys if key not in metadata]
    if missing:
        raise ArtifactError(f"Artifact metadata missing required keys: {missing}.")

    if metadata["schema_version"] != ARTIFACT_SCHEMA_VERSION:
        raise ArtifactError(
            f"Unsupported artifact schema_version {metadata['schema_version']!r}; "
            f"expected {ARTIFACT_SCHEMA_VERSION!r}."
        )

    meta_features = int(metadata["expected_features"])
    meta_classes = int(metadata["num_classes"])
    if expected_features is not None and meta_features != expected_features:
        raise ArtifactError(
            f"Artifact expected_features ({meta_features}) != required ({expected_features})."
        )
    if expected_num_classes is not None and meta_classes != expected_num_classes:
        raise ArtifactError(
            f"Artifact num_classes ({meta_classes}) != required ({expected_num_classes})."
        )

    if verify_checksum:
        actual_sha = _sha256_file(model_path)
        if actual_sha != metadata["model_sha256"]:
            raise ArtifactError(
                f"Checksum mismatch for {model_path}: expected {metadata['model_sha256']}, "
                f"got {actual_sha}."
            )

    try:
        effective_mmap = mmap_mode if int(metadata.get("compression_level", 1)) == 0 else None
        pipeline = joblib.load(model_path, mmap_mode=effective_mmap)
    except Exception as exc:
        raise ArtifactError(f"Failed to deserialize model artifact at {model_path}: {exc}") from exc

    if not hasattr(pipeline, "predict"):
        raise ArtifactError(f"Loaded object from {model_path} does not implement predict().")

    pipeline_features = get_pipeline_expected_features(pipeline)
    if pipeline_features is not None and pipeline_features != meta_features:
        raise ArtifactError(
            f"Loaded model expects {pipeline_features} features, but metadata declares "
            f"{meta_features}."
        )

    return ClassicalModelArtifact(
        pipeline=pipeline,
        metadata=metadata,
        artifact_dir=target_dir,
    )


def verify_artifact_roundtrip(
    original_pipeline: Any,
    artifact_dir: Path,
    sample_features: np.ndarray,
    *,
    expected_features: int = FLATTENED_FEATURES,
    expected_num_classes: int = NUM_CLASSES,
    atol: float = 1e-6,
    mmap_mode: str | None = None,
) -> dict[str, object]:
    """Reload a saved artifact and confirm prediction equivalence against the in-memory model."""
    reloaded = load_classical_artifact(
        artifact_dir,
        expected_features=expected_features,
        expected_num_classes=expected_num_classes,
        verify_checksum=True,
        mmap_mode=mmap_mode,
    )
    preds_before = predict_from_features(
        original_pipeline, sample_features, expected_features=expected_features
    )
    preds_after = predict_from_features(
        reloaded.pipeline, sample_features, expected_features=expected_features
    )
    if not np.array_equal(preds_before, preds_after):
        mismatches = int(np.count_nonzero(preds_before != preds_after))
        raise ArtifactError(
            f"Round-trip prediction mismatch: {mismatches}/{preds_before.size} labels differ."
        )

    max_score_diff: float | None = None
    score_method: str | None = None
    for method in ("predict_proba", "decision_function"):
        if hasattr(original_pipeline, method) and hasattr(reloaded.pipeline, method):
            try:
                before_scores = np.asarray(getattr(original_pipeline, method)(sample_features))
                after_scores = np.asarray(getattr(reloaded.pipeline, method)(sample_features))
            except Exception:
                continue
            if before_scores.shape == after_scores.shape:
                diff = float(np.max(np.abs(before_scores - after_scores)))
                if diff > atol:
                    raise ArtifactError(
                        f"Round-trip {method} max abs diff ({diff}) exceeded tolerance ({atol})."
                    )
                max_score_diff = diff
                score_method = method
                break

    return {
        "samples_checked": int(sample_features.shape[0]),
        "labels_identical": True,
        "score_method": score_method,
        "max_score_abs_diff": max_score_diff,
        "checksum_verified": True,
    }
