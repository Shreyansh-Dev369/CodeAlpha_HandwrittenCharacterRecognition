"""Image loading, validation, orientation checks, resizing, and normalization helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from inkvision.data.orientation import orient_emnist_image
from inkvision.exceptions import ConfigurationError
from inkvision.preprocessing.config import CANONICAL_IMAGE_SIZE, NormalizationConfig


def load_grayscale_image(source: Path | str | Image.Image | np.ndarray) -> np.ndarray:
    """Load an image source into a contiguous 2D ``uint8`` grayscale array."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.is_file():
            raise FileNotFoundError(f"Image file does not exist: {path}")
        with Image.open(path) as img:
            return ensure_grayscale_uint8(img)
    return ensure_grayscale_uint8(source)


def ensure_grayscale_uint8(image: Image.Image | np.ndarray) -> np.ndarray:
    """Convert a Pillow image or NumPy array to a 2D ``uint8`` grayscale ``(H, W)`` array."""
    if isinstance(image, Image.Image):
        if image.mode in ("RGBA", "LA"):
            # Composite transparent drawings over black? Detect background from opaque pixels.
            rgba = np.asarray(image.convert("RGBA"), dtype=np.float32)
            alpha = rgba[:, :, 3:4] / 255.0
            rgb = rgba[:, :, :3]
            gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
            opaque = alpha[:, :, 0] > 0.1
            bg_val = 255.0 if (opaque.any() and float(np.median(gray[opaque])) < 127.0) else 0.0
            composited = gray * alpha[:, :, 0] + bg_val * (1.0 - alpha[:, :, 0])
            return np.clip(np.rint(composited), 0, 255).astype(np.uint8)
        return np.ascontiguousarray(np.asarray(image.convert("L"), dtype=np.uint8))

    if not isinstance(image, np.ndarray):
        raise ConfigurationError(f"Unsupported image type: {type(image).__name__}.")

    arr = image
    if arr.size == 0:
        raise ConfigurationError("Image array cannot be empty.")

    if arr.ndim == 2:
        gray = arr
    elif arr.ndim == 3 and arr.shape[2] == 1:
        gray = arr[:, :, 0]
    elif arr.ndim == 3 and arr.shape[2] in (3, 4):
        if arr.dtype == np.uint8:
            pil = Image.fromarray(arr)
            return ensure_grayscale_uint8(pil)
        rgb = arr[:, :, :3].astype(np.float32)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]
    else:
        raise ConfigurationError(
            f"Expected 2D grayscale or HxWx(1|3|4) image array, got shape {arr.shape}."
        )

    if gray.dtype == np.uint8:
        return np.ascontiguousarray(gray)
    if np.issubdtype(gray.dtype, np.floating):
        if not np.isfinite(gray).all():
            raise ConfigurationError("Image array contains NaN or Inf values.")
        max_val = float(gray.max())
        min_val = float(gray.min())
        if min_val < 0.0:
            raise ConfigurationError(f"Floating-point image has negative values (min={min_val}).")
        scaled = gray * 255.0 if max_val <= 1.0 else gray
        if float(scaled.max()) > 255.0:
            raise ConfigurationError(
                f"Floating-point image values exceed 255.0 (max={float(scaled.max())})."
            )
        return np.clip(np.rint(scaled), 0, 255).astype(np.uint8)
    if np.issubdtype(gray.dtype, np.integer):
        if int(gray.min()) < 0 or int(gray.max()) > 255:
            lo, hi = int(gray.min()), int(gray.max())
            raise ConfigurationError(
                f"Integer image values must lie in [0, 255], got [{lo}, {hi}]."
            )
        return np.ascontiguousarray(gray.astype(np.uint8))
    raise ConfigurationError(f"Unsupported image dtype: {gray.dtype}.")


def validate_canonical_image_array(images: np.ndarray, *, expected_ndim: int | None = None) -> None:
    """Validate canonical ``28x28`` array shapes and finite pixel values."""
    if not isinstance(images, np.ndarray):
        raise ConfigurationError(f"Expected numpy.ndarray, got {type(images).__name__}.")
    if expected_ndim is not None and images.ndim != expected_ndim:
        raise ConfigurationError(f"Expected {expected_ndim}D array, got shape {images.shape}.")
    if images.ndim == 2:
        spatial = images.shape
    elif images.ndim == 3:
        spatial = images.shape[1:]
    elif images.ndim == 4:
        if images.shape[1] != 1:
            raise ConfigurationError(f"Expected single channel (N, 1, 28, 28), got {images.shape}.")
        spatial = images.shape[2:]
    else:
        raise ConfigurationError(f"Unsupported image array rank {images.ndim}: {images.shape}.")

    if spatial != CANONICAL_IMAGE_SIZE:
        raise ConfigurationError(f"Expected spatial size {CANONICAL_IMAGE_SIZE}, got {spatial}.")
    if np.issubdtype(images.dtype, np.floating) and not np.isfinite(images).all():
        raise ConfigurationError("Image array contains NaN or Inf values.")


def correct_emnist_orientation(image: np.ndarray) -> np.ndarray:
    """Reuse the Phase 2 verified EMNIST transpose orientation correction."""
    return orient_emnist_image(image)


def adapt_polarity_to_emnist(gray_uint8: np.ndarray, *, border_px: int = 2) -> np.ndarray:
    """Ensure dark background / bright stroke ink matching EMNIST convention.

    Uses the median border intensity so thin dark ink on white paper inverts cleanly
    without altering already dark-background canvas strokes.
    """
    h, w = gray_uint8.shape
    pad = max(1, min(border_px, h // 4, w // 4))
    border = np.concatenate(
        [
            gray_uint8[:pad, :].ravel(),
            gray_uint8[-pad:, :].ravel(),
            gray_uint8[pad:-pad, :pad].ravel(),
            gray_uint8[pad:-pad, -pad:].ravel(),
        ]
    )
    if border.size > 0 and float(np.median(border)) > 127.0:
        return np.ascontiguousarray(255 - gray_uint8)
    return np.ascontiguousarray(gray_uint8)


def crop_and_center_resize(
    gray_uint8: np.ndarray,
    *,
    output_size: tuple[int, int] = CANONICAL_IMAGE_SIZE,
    content_box: int = 20,
    foreground_threshold: float = 0.08,
) -> np.ndarray:
    """Crop active foreground ink, preserve aspect ratio, and center on a ``28x28`` canvas.

    Uses Pillow ``BICUBIC`` resampling to keep thin anti-aliased strokes intact
    without hard binarization or morphological distortion.
    """
    if gray_uint8.ndim != 2 or gray_uint8.dtype != np.uint8:
        raise ConfigurationError("crop_and_center_resize expects a 2D uint8 grayscale array.")

    cutoff = foreground_threshold * 255.0
    mask = gray_uint8 > cutoff
    if not mask.any():
        return np.zeros(output_size, dtype=np.uint8)

    ys, xs = np.nonzero(mask)
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    crop = gray_uint8[y0:y1, x0:x1]

    crop_h, crop_w = crop.shape
    scale = content_box / max(crop_h, crop_w)
    new_w = max(1, round(crop_w * scale))
    new_h = max(1, round(crop_h * scale))

    resized = Image.fromarray(crop, mode="L").resize((new_w, new_h), Image.Resampling.BICUBIC)
    canvas = Image.new("L", output_size, color=0)
    paste_x = (output_size[1] - new_w) // 2
    paste_y = (output_size[0] - new_h) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return np.ascontiguousarray(np.asarray(canvas, dtype=np.uint8))


def normalize_array(
    images: np.ndarray,
    config: NormalizationConfig,
) -> np.ndarray:
    """Convert ``uint8`` pixel values ``[0, 255]`` to normalized ``float32`` arrays."""
    if images.dtype == np.uint8:
        arr = images.astype(np.float32) / 255.0
    elif np.issubdtype(images.dtype, np.floating):
        if not np.isfinite(images).all():
            raise ConfigurationError("Cannot normalize array containing NaN or Inf values.")
        max_val = float(images.max()) if images.size else 0.0
        min_val = float(images.min()) if images.size else 0.0
        if min_val < 0.0:
            raise ConfigurationError(
                f"Expected non-negative pixel values before normalization, got min={min_val}."
            )
        if max_val > 1.0:
            if max_val > 255.0:
                raise ConfigurationError(f"Pixel values exceed 255.0 (max={max_val}).")
            arr = images.astype(np.float32) / 255.0
        else:
            arr = images.astype(np.float32, copy=True)
    else:
        raise ConfigurationError(f"Unsupported dtype for normalization: {images.dtype}.")

    if config.mode == "standardize":
        assert config.mean is not None and config.std is not None
        arr = (arr - np.float32(config.mean)) / np.float32(config.std)
    return np.ascontiguousarray(arr, dtype=np.float32)
