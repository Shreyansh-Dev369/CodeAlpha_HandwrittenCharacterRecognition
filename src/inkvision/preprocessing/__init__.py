"""Reusable image preprocessing, dataset loaders, and training-only augmentation."""

from inkvision.preprocessing.augmentation import build_train_augmentation
from inkvision.preprocessing.config import (
    CANONICAL_CHANNELS,
    CANONICAL_IMAGE_SIZE,
    FLATTENED_FEATURES,
    PREPROCESSING_VERSION,
    AugmentationConfig,
    NormalizationConfig,
    PreprocessingConfig,
)
from inkvision.preprocessing.dataset import (
    CACHE_FILENAMES,
    DataLoaderBundle,
    create_dataloaders,
    create_emnist_dataset,
    create_train_val_indices,
    iter_flattened_batches,
    load_memmap_split,
    prepare_memmap_cache,
)
from inkvision.preprocessing.pipeline import ImagePreprocessor, fit_train_normalization_stats
from inkvision.preprocessing.validation import (
    adapt_polarity_to_emnist,
    correct_emnist_orientation,
    crop_and_center_resize,
    ensure_grayscale_uint8,
    load_grayscale_image,
    normalize_array,
    validate_canonical_image_array,
)

__all__ = [
    "CACHE_FILENAMES",
    "CANONICAL_CHANNELS",
    "CANONICAL_IMAGE_SIZE",
    "FLATTENED_FEATURES",
    "PREPROCESSING_VERSION",
    "AugmentationConfig",
    "DataLoaderBundle",
    "ImagePreprocessor",
    "NormalizationConfig",
    "PreprocessingConfig",
    "adapt_polarity_to_emnist",
    "build_train_augmentation",
    "correct_emnist_orientation",
    "create_dataloaders",
    "create_emnist_dataset",
    "create_train_val_indices",
    "crop_and_center_resize",
    "ensure_grayscale_uint8",
    "fit_train_normalization_stats",
    "iter_flattened_batches",
    "load_grayscale_image",
    "load_memmap_split",
    "normalize_array",
    "prepare_memmap_cache",
    "validate_canonical_image_array",
]
