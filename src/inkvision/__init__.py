"""InkVision: 62-class handwritten character recognition foundation package."""

from inkvision.config import (
    DATASET_NAME,
    DATASET_SPLIT,
    DEFAULT_SEED,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    NUM_DIGITS,
    NUM_LOWERCASE,
    NUM_UPPERCASE,
    PROJECT_NAME,
    DatasetConfig,
    ProjectConfig,
    TrainingConfig,
)
from inkvision.exceptions import (
    ArtifactError,
    ConfigurationError,
    DatasetNotReadyError,
    InkVisionError,
    PathResolutionError,
)

__version__ = "0.1.0"

__all__ = [
    "DATASET_NAME",
    "DATASET_SPLIT",
    "DEFAULT_SEED",
    "IMAGE_CHANNELS",
    "IMAGE_SIZE",
    "NUM_CLASSES",
    "NUM_DIGITS",
    "NUM_LOWERCASE",
    "NUM_UPPERCASE",
    "PROJECT_NAME",
    "ArtifactError",
    "ConfigurationError",
    "DatasetConfig",
    "DatasetNotReadyError",
    "InkVisionError",
    "PathResolutionError",
    "ProjectConfig",
    "TrainingConfig",
    "__version__",
]
