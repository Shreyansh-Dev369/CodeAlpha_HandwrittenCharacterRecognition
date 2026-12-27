"""Typed configurations and train-only class weighting for InkVision CNN experiments."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from inkvision.config import DEFAULT_SEED, IMAGE_CHANNELS, IMAGE_SIZE, NUM_CLASSES
from inkvision.exceptions import ConfigurationError
from inkvision.preprocessing.config import AugmentationConfig

VALID_OPTIMIZERS: tuple[str, ...] = ("adamw", "adam", "sgd")
VALID_SCHEDULERS: tuple[str, ...] = ("cosine", "plateau", "none")
VALID_EARLY_STOP_METRICS: tuple[str, ...] = ("macro_f1", "val_loss")
VALID_DEVICES: tuple[str, ...] = ("auto", "cpu", "cuda")


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class CNNArchitectureConfig:
    """Immutable specification for ``InkVisionCNN``."""

    in_channels: int = IMAGE_CHANNELS
    num_classes: int = NUM_CLASSES
    image_size: tuple[int, int] = IMAGE_SIZE
    channels: tuple[int, int, int] = (32, 64, 96)
    convs_per_stage: tuple[int, int, int] = (1, 1, 1)
    head_dim: int = 192
    dropout_conv: float = 0.10
    dropout_head: float = 0.30
    use_batch_norm: bool = True

    def __post_init__(self) -> None:
        if not _is_strict_int(self.in_channels) or self.in_channels <= 0:
            raise ConfigurationError("in_channels must be a positive integer.")
        if not _is_strict_int(self.num_classes) or self.num_classes < 2:
            raise ConfigurationError("num_classes must be an integer >= 2.")
        if len(self.image_size) != 2 or not all(
            _is_strict_int(d) and d >= 8 for d in self.image_size
        ):
            raise ConfigurationError("image_size must contain two integers >= 8.")
        if len(self.channels) != 3 or not all(_is_strict_int(c) and c > 0 for c in self.channels):
            raise ConfigurationError("channels must contain three positive integers.")
        if len(self.convs_per_stage) != 3 or not all(
            _is_strict_int(n) and 1 <= n <= 3 for n in self.convs_per_stage
        ):
            raise ConfigurationError("convs_per_stage must contain three integers in [1, 3].")
        if not _is_strict_int(self.head_dim) or self.head_dim <= 0:
            raise ConfigurationError("head_dim must be a positive integer.")
        if not _is_finite_real(self.dropout_conv) or not (0.0 <= self.dropout_conv < 1.0):
            raise ConfigurationError("dropout_conv must be in [0.0, 1.0).")
        if not _is_finite_real(self.dropout_head) or not (0.0 <= self.dropout_head < 1.0):
            raise ConfigurationError("dropout_head must be in [0.0, 1.0).")
        if not isinstance(self.use_batch_norm, bool):
            raise ConfigurationError("use_batch_norm must be a boolean.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "in_channels": self.in_channels,
            "num_classes": self.num_classes,
            "image_size": list(self.image_size),
            "channels": list(self.channels),
            "convs_per_stage": list(self.convs_per_stage),
            "head_dim": self.head_dim,
            "dropout_conv": self.dropout_conv,
            "dropout_head": self.dropout_head,
            "use_batch_norm": self.use_batch_norm,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CNNArchitectureConfig:
        raw_size = data.get("image_size", IMAGE_SIZE)
        raw_channels = data.get("channels", (32, 64, 96))
        raw_depth = data.get("convs_per_stage", (1, 1, 1))
        return cls(
            in_channels=int(data["in_channels"]),
            num_classes=int(data["num_classes"]),
            image_size=(int(raw_size[0]), int(raw_size[1])),
            channels=(int(raw_channels[0]), int(raw_channels[1]), int(raw_channels[2])),
            convs_per_stage=(int(raw_depth[0]), int(raw_depth[1]), int(raw_depth[2])),
            head_dim=int(data["head_dim"]),
            dropout_conv=float(data["dropout_conv"]),
            dropout_head=float(data["dropout_head"]),
            use_batch_norm=bool(data["use_batch_norm"]),
        )


@dataclass(frozen=True)
class CNNTrainingConfig:
    """Immutable configuration for reproducible validation-only CNN training."""

    run_id: str
    seed: int = DEFAULT_SEED
    val_fraction: float = 0.1
    batch_size: int = 256
    eval_batch_size: int = 512
    epochs: int = 8
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    optimizer: str = "adamw"
    scheduler: str = "cosine"
    momentum: float = 0.9
    class_weight_power: float = 0.0
    label_smoothing: float = 0.0
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 1e-4
    early_stopping_metric: str = "macro_f1"
    grad_clip_norm: float | None = 5.0
    use_amp: bool = False
    device: str = "auto"
    num_threads: int | None = None
    num_workers: int = 0
    train_subset_size: int | None = None
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    evaluation_split: str = "val"
    notes: str = ""

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise ConfigurationError("run_id must be a non-empty string.")
        if not _is_strict_int(self.seed) or not (0 <= self.seed <= 2**32 - 1):
            raise ConfigurationError("seed must be an integer in [0, 2**32 - 1].")
        if not _is_finite_real(self.val_fraction) or not (0.0 < self.val_fraction < 0.5):
            raise ConfigurationError("val_fraction must be strictly between 0.0 and 0.5.")
        if not _is_strict_int(self.batch_size) or self.batch_size <= 0:
            raise ConfigurationError("batch_size must be a positive integer.")
        if not _is_strict_int(self.eval_batch_size) or self.eval_batch_size <= 0:
            raise ConfigurationError("eval_batch_size must be a positive integer.")
        if not _is_strict_int(self.epochs) or self.epochs <= 0:
            raise ConfigurationError("epochs must be a positive integer.")
        if not _is_finite_real(self.learning_rate) or self.learning_rate <= 0:
            raise ConfigurationError("learning_rate must be a positive finite number.")
        if not _is_finite_real(self.weight_decay) or self.weight_decay < 0:
            raise ConfigurationError("weight_decay must be a non-negative finite number.")
        if self.optimizer not in VALID_OPTIMIZERS:
            raise ConfigurationError(
                f"Unsupported optimizer {self.optimizer!r}; expected {VALID_OPTIMIZERS}."
            )
        if self.scheduler not in VALID_SCHEDULERS:
            raise ConfigurationError(
                f"Unsupported scheduler {self.scheduler!r}; expected {VALID_SCHEDULERS}."
            )
        if not _is_finite_real(self.momentum) or not (0.0 <= self.momentum < 1.0):
            raise ConfigurationError("momentum must be in [0.0, 1.0).")
        if not _is_finite_real(self.class_weight_power) or not (
            0.0 <= self.class_weight_power <= 1.0
        ):
            raise ConfigurationError("class_weight_power must be in [0.0, 1.0].")
        if not _is_finite_real(self.label_smoothing) or not (0.0 <= self.label_smoothing < 0.5):
            raise ConfigurationError("label_smoothing must be in [0.0, 0.5).")
        if not _is_strict_int(self.early_stopping_patience) or self.early_stopping_patience <= 0:
            raise ConfigurationError("early_stopping_patience must be a positive integer.")
        if not _is_finite_real(self.early_stopping_min_delta) or self.early_stopping_min_delta < 0:
            raise ConfigurationError("early_stopping_min_delta must be non-negative.")
        if self.early_stopping_metric not in VALID_EARLY_STOP_METRICS:
            raise ConfigurationError(
                f"Unsupported early_stopping_metric {self.early_stopping_metric!r}; "
                f"expected {VALID_EARLY_STOP_METRICS}."
            )
        if self.grad_clip_norm is not None and (
            not _is_finite_real(self.grad_clip_norm) or self.grad_clip_norm <= 0
        ):
            raise ConfigurationError("grad_clip_norm must be None or positive finite float.")
        if self.device not in VALID_DEVICES:
            raise ConfigurationError(
                f"Unsupported device {self.device!r}; expected {VALID_DEVICES}."
            )
        if self.num_threads is not None and (
            not _is_strict_int(self.num_threads) or self.num_threads <= 0
        ):
            raise ConfigurationError("num_threads must be None or a positive integer.")
        if not _is_strict_int(self.num_workers) or self.num_workers < 0:
            raise ConfigurationError("num_workers must be a non-negative integer.")
        if self.train_subset_size is not None and (
            not _is_strict_int(self.train_subset_size) or self.train_subset_size <= 0
        ):
            raise ConfigurationError("train_subset_size must be None or a positive integer.")
        if self.evaluation_split != "val":
            raise ConfigurationError(
                "Phase 5 CNN training must evaluate on 'val' only; "
                f"got evaluation_split={self.evaluation_split!r}. Official test evaluation "
                "is reserved for Phase 6."
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "seed": self.seed,
            "val_fraction": self.val_fraction,
            "batch_size": self.batch_size,
            "eval_batch_size": self.eval_batch_size,
            "epochs": self.epochs,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "momentum": self.momentum,
            "class_weight_power": self.class_weight_power,
            "label_smoothing": self.label_smoothing,
            "early_stopping_patience": self.early_stopping_patience,
            "early_stopping_min_delta": self.early_stopping_min_delta,
            "early_stopping_metric": self.early_stopping_metric,
            "grad_clip_norm": self.grad_clip_norm,
            "use_amp": self.use_amp,
            "device": self.device,
            "num_threads": self.num_threads,
            "num_workers": self.num_workers,
            "train_subset_size": self.train_subset_size,
            "augmentation": self.augmentation.to_dict(),
            "evaluation_split": self.evaluation_split,
            "test_partition_used": False,
            "notes": self.notes,
        }


def compute_train_class_weights(
    train_labels: np.ndarray,
    *,
    num_classes: int = NUM_CLASSES,
    power: float = 0.0,
) -> np.ndarray | None:
    """Compute normalized inverse-frequency class weights strictly from training labels.

    ``power=0.0`` disables weighting (returns ``None``). Mild values such as ``0.35``
    or ``0.5`` boost rare lowercase classes without causing extreme gradient variance.
    """
    if power <= 0.0:
        return None
    if power > 1.0:
        raise ConfigurationError(f"power must be in [0.0, 1.0], got {power}.")

    labels = np.asarray(train_labels, dtype=np.int64)
    if labels.ndim != 1 or labels.size == 0:
        raise ConfigurationError("train_labels must be a non-empty 1D array.")
    counts = np.bincount(labels, minlength=num_classes).astype(np.float64)
    if counts.shape[0] != num_classes:
        raise ConfigurationError(
            f"train_labels contain class indices >= num_classes ({num_classes})."
        )
    safe_counts = np.maximum(counts, 1.0)
    raw = np.power(labels.size / (num_classes * safe_counts), power)
    present = counts > 0
    if not present.any():
        raise ConfigurationError("No classes present in train_labels.")
    raw[~present] = 0.0
    mean_weight = float(raw[present].mean())
    if mean_weight <= 0.0:
        raise ConfigurationError("Computed class weights have non-positive mean.")
    return (raw / mean_weight).astype(np.float32)
