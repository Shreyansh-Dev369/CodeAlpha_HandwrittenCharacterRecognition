"""Configuration, split-isolation guards, and subset helpers for classical ML."""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from inkvision.config import DEFAULT_SEED, NUM_CLASSES
from inkvision.exceptions import ConfigurationError
from inkvision.preprocessing.config import FLATTENED_FEATURES

VALID_SCALERS: tuple[str, ...] = ("none", "standard")
SUPPORTED_MODELS: tuple[str, ...] = (
    "dummy_majority",
    "logreg_sgd",
    "linear_svm_sgd",
    "logreg_lbfgs",
    "linear_svc",
    "random_forest",
)
STREAMING_MODELS: frozenset[str] = frozenset({"logreg_sgd", "linear_svm_sgd"})


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_json_value(value: object, path: str) -> None:
    if value is None or isinstance(value, (str, bool)):
        return
    if isinstance(value, int):
        return
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ConfigurationError(f"Hyperparameter {path} must be finite, got {value!r}.")
        return
    if isinstance(value, (list, tuple)):
        for idx, item in enumerate(value):
            _validate_json_value(item, f"{path}[{idx}]")
        return
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ConfigurationError(f"Hyperparameter dict key at {path} must be str.")
            _validate_json_value(item, f"{path}.{key}")
        return
    raise ConfigurationError(
        f"Hyperparameter {path} has unsupported non-JSON type {type(value).__name__}."
    )


@dataclass(frozen=True)
class ClassicalExperimentConfig:
    """Immutable configuration for a single classical ML baseline run."""

    run_id: str
    model_name: str
    hyperparameters: dict[str, Any] = field(default_factory=dict)
    scaler: str = "none"
    val_fraction: float = 0.1
    seed: int = DEFAULT_SEED
    batch_size: int = 4096
    epochs: int = 1
    train_subset_size: int | None = None
    expected_features: int = FLATTENED_FEATURES
    num_classes: int = NUM_CLASSES
    evaluation_split: str = "val"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ConfigurationError("run_id must be a non-empty string.")
        if self.model_name not in SUPPORTED_MODELS:
            raise ConfigurationError(
                f"Unsupported model_name {self.model_name!r}; expected one of {SUPPORTED_MODELS}."
            )
        if not isinstance(self.hyperparameters, dict):
            raise ConfigurationError("hyperparameters must be a dictionary.")
        _validate_json_value(self.hyperparameters, "hyperparameters")
        if self.scaler not in VALID_SCALERS:
            raise ConfigurationError(
                f"Unsupported scaler {self.scaler!r}; expected one of {VALID_SCALERS}."
            )
        if not _is_finite_real(self.val_fraction) or not (0.0 < self.val_fraction < 0.5):
            raise ConfigurationError("val_fraction must be strictly between 0.0 and 0.5.")
        if not _is_strict_int(self.seed) or not (0 <= self.seed <= 2**32 - 1):
            raise ConfigurationError("seed must be an integer in [0, 2**32 - 1].")
        if not _is_strict_int(self.batch_size) or self.batch_size <= 0:
            raise ConfigurationError("batch_size must be a positive integer.")
        if not _is_strict_int(self.epochs) or self.epochs <= 0:
            raise ConfigurationError("epochs must be a positive integer.")
        if self.train_subset_size is not None and (
            not _is_strict_int(self.train_subset_size) or self.train_subset_size <= 0
        ):
            raise ConfigurationError("train_subset_size must be None or a positive integer.")
        if not _is_strict_int(self.expected_features) or self.expected_features <= 0:
            raise ConfigurationError("expected_features must be a positive integer.")
        if not _is_strict_int(self.num_classes) or self.num_classes < 2:
            raise ConfigurationError("num_classes must be an integer >= 2.")
        if self.evaluation_split != "val":
            raise ConfigurationError(
                "Phase 4 classical baseline experiments must evaluate on 'val' only; "
                f"got evaluation_split={self.evaluation_split!r}. Official test evaluation "
                "is reserved for final model assessment after model selection."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "model_name": self.model_name,
            "hyperparameters": dict(self.hyperparameters),
            "scaler": self.scaler,
            "val_fraction": self.val_fraction,
            "seed": self.seed,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "train_subset_size": self.train_subset_size,
            "expected_features": self.expected_features,
            "num_classes": self.num_classes,
            "evaluation_split": self.evaluation_split,
            "test_partition_used": False,
            "notes": self.notes,
        }


def is_streaming_model(model_name: str) -> bool:
    """Return True if ``model_name`` supports mini-batch ``partial_fit`` training."""
    if model_name not in SUPPORTED_MODELS:
        raise ConfigurationError(f"Unsupported model_name {model_name!r}.")
    return model_name in STREAMING_MODELS


def assert_train_val_isolation(
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    n_train_total: int,
) -> None:
    """Verify train and validation index arrays are disjoint and strictly within official train.

    Raises:
        ConfigurationError: If indices are non-1D, out of bounds, duplicated, or overlapping.
    """
    if n_train_total <= 0:
        raise ConfigurationError(f"n_train_total must be positive, got {n_train_total}.")

    tr = np.asarray(train_indices)
    va = np.asarray(val_indices)
    if tr.ndim != 1 or va.ndim != 1:
        raise ConfigurationError("train_indices and val_indices must be 1D arrays.")
    if tr.size == 0 or va.size == 0:
        raise ConfigurationError("train_indices and val_indices must both be non-empty.")
    if not np.issubdtype(tr.dtype, np.integer) or not np.issubdtype(va.dtype, np.integer):
        raise ConfigurationError("train_indices and val_indices must contain integer indices.")

    if int(tr.min()) < 0 or int(tr.max()) >= n_train_total:
        raise ConfigurationError(
            f"train_indices out of bounds for official train length {n_train_total}."
        )
    if int(va.min()) < 0 or int(va.max()) >= n_train_total:
        raise ConfigurationError(
            f"val_indices out of bounds for official train length {n_train_total}."
        )

    tr_unique = np.unique(tr)
    va_unique = np.unique(va)
    if tr_unique.size != tr.size:
        raise ConfigurationError("train_indices contains duplicate indices.")
    if va_unique.size != va.size:
        raise ConfigurationError("val_indices contains duplicate indices.")

    overlap = np.intersect1d(tr_unique, va_unique, assume_unique=True)
    if overlap.size > 0:
        raise ConfigurationError(
            f"Data leakage detected: {overlap.size} indices appear in both train and val."
        )


def hash_indices(indices: np.ndarray) -> str:
    """Return a deterministic SHA-256 hex digest of sorted int64 split indices."""
    arr = np.sort(np.asarray(indices, dtype=np.int64))
    return hashlib.sha256(arr.tobytes()).hexdigest()


def create_stratified_subset(
    indices: np.ndarray,
    labels: np.ndarray,
    *,
    max_samples: int,
    seed: int = DEFAULT_SEED,
) -> np.ndarray:
    """Select a deterministic stratified subset strictly from ``indices``.

    Guarantees at least 1 sample per class present in ``indices`` whenever
    ``max_samples`` is at least the number of unique classes.
    """
    if not _is_strict_int(max_samples) or max_samples <= 0:
        raise ConfigurationError(f"max_samples must be a positive integer, got {max_samples!r}.")

    idx_arr = np.asarray(indices, dtype=np.int64)
    if idx_arr.ndim != 1 or idx_arr.size == 0:
        raise ConfigurationError("indices must be a non-empty 1D array.")
    if max_samples >= idx_arr.size:
        return np.sort(idx_arr.copy())

    subset_labels = np.asarray(labels[idx_arr])
    classes, counts = np.unique(subset_labels, return_counts=True)
    if max_samples < classes.size:
        raise ConfigurationError(
            f"max_samples ({max_samples}) is smaller than class count ({classes.size})."
        )

    # Largest-remainder proportional allocation with floor of 1 per class.
    total = int(counts.sum())
    raw_quotas = counts * (max_samples / total)
    alloc = np.maximum(1, np.floor(raw_quotas).astype(np.int64))
    alloc = np.minimum(alloc, counts)

    diff = max_samples - int(alloc.sum())
    if diff > 0:
        remainders = raw_quotas - np.floor(raw_quotas)
        order = np.argsort(-remainders)
        for pos in order:
            if diff == 0:
                break
            room = int(counts[pos] - alloc[pos])
            if room > 0:
                take = min(room, diff)
                alloc[pos] += take
                diff -= take
    elif diff < 0:
        remainders = raw_quotas - np.floor(raw_quotas)
        order = np.argsort(remainders)
        for pos in order:
            if diff == 0:
                break
            reducible = int(alloc[pos] - 1)
            if reducible > 0:
                drop = min(reducible, -diff)
                alloc[pos] -= drop
                diff += drop

    rng = np.random.default_rng(seed)
    chosen_parts: list[np.ndarray] = []
    for cls, take in zip(classes, alloc, strict=True):
        cls_positions = idx_arr[subset_labels == cls]
        picked = rng.choice(cls_positions, size=int(take), replace=False)
        chosen_parts.append(picked)

    return np.sort(np.concatenate(chosen_parts)).astype(np.int64)
