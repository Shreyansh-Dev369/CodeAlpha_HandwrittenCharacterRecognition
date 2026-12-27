"""Atomic PyTorch checkpoint saving, loading, and inference-bundle validation."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import torch

from inkvision.exceptions import ArtifactError
from inkvision.models.cnn.architecture import InkVisionCNN, build_cnn_model, count_parameters
from inkvision.models.cnn.config import CNNArchitectureConfig

CHECKPOINT_SCHEMA_VERSION = "1.0.0"
BEST_CHECKPOINT_FILENAME = "best_checkpoint.pt"
LAST_CHECKPOINT_FILENAME = "last_checkpoint.pt"
MODEL_METADATA_FILENAME = "model_metadata.json"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _atomic_torch_save(payload: dict[str, Any], target_path: Path) -> Path:
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(f"{target.suffix}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target)
    except Exception as exc:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ArtifactError(f"Failed to save CNN checkpoint to {target}: {exc}") from exc
    return target


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(f"{target.suffix}.tmp")
    tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, target)
    return target


def save_cnn_checkpoint(
    checkpoint_path: Path,
    *,
    model: InkVisionCNN,
    epoch: int,
    best_metric: float,
    best_metric_name: str,
    arch_config: CNNArchitectureConfig,
    train_config_dict: dict[str, Any],
    preprocessing_metadata: dict[str, Any],
    class_records: list[dict[str, object]],
    history: list[dict[str, Any]],
    dataset_manifest: dict[str, object] | None = None,
    split_metadata: dict[str, object] | None = None,
    software_environment: dict[str, object] | None = None,
    optimizer_state_dict: dict[str, Any] | None = None,
    scheduler_state_dict: dict[str, Any] | None = None,
    val_metrics_summary: dict[str, object] | None = None,
    model_version: str = "1.0.0",
    include_optimizer: bool = False,
) -> tuple[Path, str]:
    """Save a safe ``weights_only``-compatible CNN checkpoint atomically.

    Only pure Python containers and tensor state dicts are serialized so loading
    succeeds cleanly under ``torch.load(..., weights_only=True)``.
    """
    total_params, trainable_params = count_parameters(model)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_version": model_version,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        "epoch": int(epoch),
        "best_metric_name": str(best_metric_name),
        "best_metric": float(best_metric),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "arch_config": arch_config.to_dict(),
        "train_config": train_config_dict,
        "preprocessing": preprocessing_metadata,
        "class_records": class_records,
        "history": history,
        "dataset_manifest": dataset_manifest,
        "split": split_metadata,
        "val_metrics_summary": val_metrics_summary,
        "software_environment": software_environment,
        "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
    }
    if include_optimizer and optimizer_state_dict is not None:
        payload["optimizer_state_dict"] = optimizer_state_dict
    if include_optimizer and scheduler_state_dict is not None:
        payload["scheduler_state_dict"] = scheduler_state_dict

    saved_path = _atomic_torch_save(payload, checkpoint_path)
    return saved_path, _sha256_file(saved_path)


def save_cnn_metadata_json(
    metadata_path: Path,
    *,
    checkpoint_path: Path,
    checkpoint_sha256: str,
    model: InkVisionCNN,
    epoch: int,
    best_metric: float,
    best_metric_name: str,
    arch_config: CNNArchitectureConfig,
    train_config_dict: dict[str, Any],
    preprocessing_metadata: dict[str, Any],
    class_records: list[dict[str, object]],
    val_metrics_summary: dict[str, object] | None,
    dataset_manifest: dict[str, object] | None,
    split_metadata: dict[str, object] | None,
    software_environment: dict[str, object] | None,
    device_info: dict[str, object] | None,
    model_version: str = "1.0.0",
) -> Path:
    """Write companion JSON metadata alongside the best CNN checkpoint."""
    total_params, trainable_params = count_parameters(model)
    payload: dict[str, Any] = {
        "schema_version": CHECKPOINT_SCHEMA_VERSION,
        "model_version": model_version,
        "model_name": "InkVisionCNN",
        "checkpoint_filename": checkpoint_path.name,
        "checkpoint_size_bytes": checkpoint_path.stat().st_size,
        "checkpoint_sha256": checkpoint_sha256,
        "best_epoch": int(epoch),
        "best_metric_name": str(best_metric_name),
        "best_metric": float(best_metric),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "arch_config": arch_config.to_dict(),
        "train_config": train_config_dict,
        "preprocessing": preprocessing_metadata,
        "num_classes": len(class_records),
        "class_records": class_records,
        "dataset_manifest": dataset_manifest,
        "split": split_metadata,
        "val_metrics_summary": val_metrics_summary,
        "device": device_info,
        "software_environment": software_environment,
        "saved_at_utc": datetime.now(UTC).isoformat(),
    }
    return _atomic_write_json(metadata_path, payload)


def load_cnn_checkpoint(
    checkpoint_path: Path,
    *,
    map_location: str | torch.device = "cpu",
    expected_num_classes: int | None = None,
    expected_sha256: str | None = None,
) -> dict[str, Any]:
    """Load and validate a CNN checkpoint dictionary safely."""
    path = Path(checkpoint_path)
    if not path.is_file():
        raise ArtifactError(f"CNN checkpoint file does not exist: {path}")

    if expected_sha256 is not None:
        actual = _sha256_file(path)
        if actual != expected_sha256:
            raise ArtifactError(
                f"CNN checkpoint checksum mismatch for {path}: expected {expected_sha256}, "
                f"got {actual}."
            )

    try:
        with torch.serialization.safe_globals([torch.torch_version.TorchVersion]):
            payload = torch.load(path, map_location=map_location, weights_only=True)
    except Exception as exc:
        raise ArtifactError(f"Failed to load CNN checkpoint at {path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ArtifactError(f"Checkpoint payload at {path} must be a dict.")

    required = ("schema_version", "arch_config", "model_state_dict", "preprocessing", "epoch")
    missing = [key for key in required if key not in payload]
    if missing:
        raise ArtifactError(f"CNN checkpoint at {path} missing required keys: {missing}.")

    if payload["schema_version"] != CHECKPOINT_SCHEMA_VERSION:
        raise ArtifactError(
            f"Unsupported CNN checkpoint schema_version {payload['schema_version']!r}; "
            f"expected {CHECKPOINT_SCHEMA_VERSION!r}."
        )

    arch_dict = payload["arch_config"]
    if expected_num_classes is not None and int(arch_dict["num_classes"]) != expected_num_classes:
        raise ArtifactError(
            f"Checkpoint num_classes ({arch_dict['num_classes']}) != required "
            f"({expected_num_classes})."
        )
    return payload


def load_cnn_for_inference(
    checkpoint_or_dir: Path,
    *,
    device: str | torch.device = "cpu",
    expected_num_classes: int | None = 62,
    verify_checksum: bool = True,
) -> tuple[InkVisionCNN, dict[str, Any]]:
    """Rebuild ``InkVisionCNN`` in ``eval()`` mode from a saved checkpoint or model directory."""
    target = Path(checkpoint_or_dir)
    expected_sha: str | None = None
    if target.is_dir():
        ckpt_path = target / BEST_CHECKPOINT_FILENAME
        meta_path = target / MODEL_METADATA_FILENAME
        if verify_checksum and meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
                expected_sha = (
                    str(meta["checkpoint_sha256"]) if "checkpoint_sha256" in meta else None
                )
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactError(f"Corrupt CNN metadata JSON at {meta_path}: {exc}") from exc
    else:
        ckpt_path = target

    payload = load_cnn_checkpoint(
        ckpt_path,
        map_location=device,
        expected_num_classes=expected_num_classes,
        expected_sha256=expected_sha,
    )
    arch_config = CNNArchitectureConfig.from_dict(payload["arch_config"])
    model = build_cnn_model(arch_config)
    try:
        model.load_state_dict(payload["model_state_dict"], strict=True)
    except RuntimeError as exc:
        raise ArtifactError(f"Incompatible model_state_dict in {ckpt_path}: {exc}") from exc
    model.to(device)
    model.eval()
    return model, payload
