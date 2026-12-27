"""Centralized configuration defaults and dataset constants for InkVision.

Note on EMNIST ByClass labels:
    Class indices must NOT be assumed to correspond directly to ASCII values.
    Exact label mapping and image orientation must be verified explicitly during
    the dataset phase against the official dataset metadata.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from pathlib import Path

from inkvision.exceptions import ConfigurationError
from inkvision.utils.paths import ProjectPaths

PROJECT_NAME = "InkVision"
DATASET_NAME = "emnist"
DATASET_SPLIT = "byclass"
NUM_DIGITS = 10
NUM_UPPERCASE = 26
NUM_LOWERCASE = 26
NUM_CLASSES = NUM_DIGITS + NUM_UPPERCASE + NUM_LOWERCASE
IMAGE_SIZE: tuple[int, int] = (28, 28)
IMAGE_CHANNELS = 1
DEFAULT_SEED = 42


def _is_strict_int(value: object) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class DatasetConfig:
    """Dataset specification for EMNIST ByClass.

    This dataclass captures immutable dataset policy only; it does not download
    or read dataset files and does not encode assumed ASCII label mappings.
    """

    name: str = DATASET_NAME
    split: str = DATASET_SPLIT
    num_classes: int = NUM_CLASSES
    image_size: tuple[int, int] = IMAGE_SIZE
    channels: int = IMAGE_CHANNELS
    preserve_official_splits: bool = True

    def __post_init__(self) -> None:
        if not self.name.strip():
            raise ConfigurationError("Dataset name must be a non-empty string.")
        if not self.split.strip():
            raise ConfigurationError("Dataset split must be a non-empty string.")
        if not _is_strict_int(self.num_classes) or self.num_classes <= 0:
            raise ConfigurationError("num_classes must be a positive integer.")
        if len(self.image_size) != 2 or not all(
            _is_strict_int(dim) and dim > 0 for dim in self.image_size
        ):
            raise ConfigurationError("image_size must contain two positive integers.")
        if not _is_strict_int(self.channels) or self.channels <= 0:
            raise ConfigurationError("channels must be a positive integer.")
        if not isinstance(self.preserve_official_splits, bool):
            raise ConfigurationError("preserve_official_splits must be a boolean.")


@dataclass(frozen=True)
class TrainingConfig:
    """Initial planning defaults for future training experiments.

    These defaults are baseline engineering placeholders, not tuned results.
    """

    seed: int = DEFAULT_SEED
    batch_size: int = 128
    epochs: int = 20
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4
    val_fraction: float = 0.1
    deterministic: bool = False

    def __post_init__(self) -> None:
        if not _is_strict_int(self.seed) or not (0 <= self.seed <= 2**32 - 1):
            raise ConfigurationError("seed must be an integer in [0, 2**32 - 1].")
        if not _is_strict_int(self.batch_size) or self.batch_size <= 0:
            raise ConfigurationError("batch_size must be a positive integer.")
        if not _is_strict_int(self.epochs) or self.epochs <= 0:
            raise ConfigurationError("epochs must be a positive integer.")
        if not _is_finite_real(self.learning_rate) or self.learning_rate <= 0:
            raise ConfigurationError("learning_rate must be a positive finite number.")
        if not _is_finite_real(self.weight_decay) or self.weight_decay < 0:
            raise ConfigurationError("weight_decay must be a non-negative finite number.")
        if not _is_finite_real(self.val_fraction) or not (0.0 < self.val_fraction < 0.5):
            raise ConfigurationError("val_fraction must be strictly between 0.0 and 0.5.")
        if not isinstance(self.deterministic, bool):
            raise ConfigurationError("deterministic must be a boolean.")


@dataclass(frozen=True)
class ProjectConfig:
    """Top-level configuration aggregating dataset, training, and path settings."""

    project_name: str = PROJECT_NAME
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    paths: ProjectPaths = field(default_factory=ProjectPaths.from_root)
    log_level: str = "INFO"

    def __post_init__(self) -> None:
        if not self.project_name.strip():
            raise ConfigurationError("project_name must be a non-empty string.")
        normalized_level = self.log_level.strip().upper()
        if normalized_level not in logging.getLevelNamesMapping():
            raise ConfigurationError(f"Unsupported log_level: {self.log_level!r}.")
        object.__setattr__(self, "log_level", normalized_level)

    @classmethod
    def default(cls, root: Path | None = None) -> ProjectConfig:
        """Create a default ProjectConfig rooted at the discovered repository root."""
        return cls(paths=ProjectPaths.from_root(root))
