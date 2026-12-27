"""Single shared preprocessing interface for training, evaluation, and inference."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from PIL import Image

from inkvision.exceptions import ConfigurationError
from inkvision.preprocessing.config import (
    FLATTENED_FEATURES,
    PreprocessingConfig,
)
from inkvision.preprocessing.validation import (
    adapt_polarity_to_emnist,
    correct_emnist_orientation,
    crop_and_center_resize,
    load_grayscale_image,
    normalize_array,
    validate_canonical_image_array,
)

if TYPE_CHECKING:
    import torch


def fit_train_normalization_stats(
    image_batches: Iterable[np.ndarray],
) -> tuple[float, float]:
    """Compute pixel mean and std on ``[0, 1]`` scale strictly from training batches.

    Never pass validation or test partitions to this function.
    """
    pixel_sum = 0.0
    pixel_sq_sum = 0.0
    pixel_count = 0

    for batch in image_batches:
        arr = np.asarray(batch)
        if arr.size == 0:
            continue
        scaled = arr.astype(np.float64) / 255.0 if arr.dtype == np.uint8 else arr.astype(np.float64)
        pixel_sum += float(scaled.sum())
        pixel_sq_sum += float(np.square(scaled).sum())
        pixel_count += int(scaled.size)

    if pixel_count == 0:
        raise ConfigurationError("Cannot compute normalization statistics from empty input.")

    mean = pixel_sum / pixel_count
    variance = max(0.0, (pixel_sq_sum / pixel_count) - (mean * mean))
    std = float(np.sqrt(variance))
    if std <= 0.0:
        raise ConfigurationError("Computed standard deviation is zero.")
    return mean, std


class ImagePreprocessor:
    """Deterministic preprocessing contract shared across classical ML, CNN, and Streamlit.

    Every image converges on the same normalized representation:
    - CNN layout: ``(N, 1, 28, 28)`` ``float32``
    - Classical ML layout: ``(N, 784)`` ``float32``
    """

    def __init__(self, config: PreprocessingConfig | None = None) -> None:
        self.config = config or PreprocessingConfig()

    def preprocess_dataset_image(
        self,
        image: np.ndarray,
        *,
        apply_orientation: bool = False,
    ) -> np.ndarray:
        """Preprocess a single ``28x28`` EMNIST image into ``(1, 28, 28)`` ``float32``."""
        arr = correct_emnist_orientation(image) if apply_orientation else np.asarray(image)
        validate_canonical_image_array(arr, expected_ndim=2)
        normalized = normalize_array(arr, self.config.normalization)
        return np.ascontiguousarray(normalized[np.newaxis, :, :], dtype=np.float32)

    def adapt_user_image(self, source: Path | str | Image.Image | np.ndarray) -> np.ndarray:
        """Adapt a canvas or uploaded image into a ``28x28`` EMNIST-style ``uint8`` frame."""
        gray = load_grayscale_image(source)
        if self.config.invert_light_background:
            gray = adapt_polarity_to_emnist(gray)
        return crop_and_center_resize(
            gray,
            output_size=self.config.image_size,
            content_box=self.config.canvas_content_box,
            foreground_threshold=self.config.crop_foreground_threshold,
        )

    def preprocess_user_image(
        self,
        source: Path | str | Image.Image | np.ndarray,
        *,
        already_canonical: bool = False,
    ) -> np.ndarray:
        """Preprocess a single user/uploaded image into ``(1, 28, 28)`` ``float32``.

        When ``already_canonical=True`` (for a pre-centered ``28x28`` dark-background
        sample), bypasses polarity/crop adaptation and applies the exact same
        normalization step used on dataset samples.
        """
        if already_canonical:
            gray = load_grayscale_image(source)
            validate_canonical_image_array(gray, expected_ndim=2)
            return self.preprocess_dataset_image(gray, apply_orientation=False)
        adapted = self.adapt_user_image(source)
        return self.preprocess_dataset_image(adapted, apply_orientation=False)

    def preprocess_for_inference(
        self,
        source: Path | str | Image.Image | np.ndarray,
        *,
        already_canonical: bool = False,
    ) -> np.ndarray:
        """Return a single batched ``(1, 1, 28, 28)`` ``float32`` array ready for model input."""
        chw = self.preprocess_user_image(source, already_canonical=already_canonical)
        return np.ascontiguousarray(chw[np.newaxis, :, :, :], dtype=np.float32)

    def preprocess_batch(
        self,
        images: np.ndarray,
        *,
        apply_orientation: bool = False,
        flatten: bool = False,
    ) -> np.ndarray:
        """Preprocess a batch of ``(N, 28, 28)`` images into ``(N, 1, 28, 28)`` or ``(N, 784)``."""
        arr = correct_emnist_orientation(images) if apply_orientation else np.asarray(images)
        validate_canonical_image_array(arr, expected_ndim=3)
        normalized = normalize_array(arr, self.config.normalization)
        if flatten:
            return np.ascontiguousarray(normalized.reshape(arr.shape[0], FLATTENED_FEATURES))
        return np.ascontiguousarray(normalized[:, np.newaxis, :, :], dtype=np.float32)

    @staticmethod
    def flatten_batch(array: np.ndarray) -> np.ndarray:
        """Flatten ``(N, 1, 28, 28)`` or ``(N, 28, 28)`` arrays into ``(N, 784)`` ``float32``."""
        validate_canonical_image_array(array)
        if array.ndim not in (3, 4):
            raise ConfigurationError(f"Expected 3D or 4D batch array, got shape {array.shape}.")
        return np.ascontiguousarray(
            array.reshape(array.shape[0], FLATTENED_FEATURES), dtype=np.float32
        )

    @staticmethod
    def to_tensor(array: np.ndarray) -> torch.Tensor:
        """Convert canonical NumPy image(s) to a contiguous ``float32`` PyTorch tensor."""
        import torch

        validate_canonical_image_array(array)
        if array.ndim == 2:
            chw = array[np.newaxis, :, :]
        elif array.ndim == 3:
            chw = array if array.shape[0] == 1 else array[:, np.newaxis, :, :]
        else:
            chw = array
        return torch.from_numpy(np.ascontiguousarray(chw, dtype=np.float32))

    def metadata(self) -> dict[str, object]:
        """Return versioned preprocessing specification suitable for artifact manifests."""
        return self.config.to_dict()
