"""In-memory image validation, canvas decoding, and shared preprocessing views."""

from __future__ import annotations

import base64
import binascii
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from app.config import (
    MAX_CANVAS_DATA_URL_CHARS,
    MAX_DISPLAY_EDGE_PX,
    MAX_IMAGE_PIXELS,
    MAX_UPLOAD_BYTES,
    SUPPORTED_PIL_FORMATS,
    SUPPORTED_UPLOAD_EXTENSIONS,
)
from app.errors import CanvasDecodeError, UploadValidationError
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.preprocessing.validation import (
    adapt_polarity_to_emnist,
    crop_and_center_resize,
    load_grayscale_image,
)

_DATA_URL_PREFIX = "data:image/png;base64,"
# Prussian ink ramp (dark paper -> vibrant ink highlights) for model tensor view
_TENSOR_RAMP_RGB = np.array(
    [
        [23, 27, 34],  # 0.0: deep graphite background
        [29, 66, 99],  # 0.35: Prussian fountain-pen blue
        [127, 167, 204],  # 0.70: steel blue midtone
        [244, 241, 234],  # 1.0: warm rag paper peak ink
    ],
    dtype=np.float32,
)
_TENSOR_RAMP_STOPS = np.array([0.0, 0.35, 0.70, 1.0], dtype=np.float32)


@dataclass(frozen=True)
class ValidatedInputImage:
    """In-memory validated image paired with safe display metadata."""

    image: Image.Image
    source_kind: str  # "canvas" or "upload"
    filename: str
    image_format: str
    original_mode: str
    width: int
    height: int
    size_bytes: int
    notes: tuple[str, ...] = ()

    def metadata_dict(self) -> dict[str, Any]:
        return {
            "source_kind": self.source_kind,
            "filename": self.filename,
            "format": self.image_format,
            "mode": self.original_mode,
            "width": self.width,
            "height": self.height,
            "size_bytes": self.size_bytes,
            "notes": list(self.notes),
        }


@dataclass(frozen=True)
class AnalysisViews:
    """Visual inspection views derived strictly from the shared ImagePreprocessor."""

    original_preview: Image.Image
    adapted_28_uint8: np.ndarray
    tensor_nchw: np.ndarray
    polarity_inverted: bool
    active_pixel_count: int
    active_fraction: float
    tensor_min: float
    tensor_max: float
    normalization_mode: str


def _composite_rgba_on_white(image: Image.Image) -> Image.Image:
    """Flatten RGBA/LA/palette-transparency images cleanly over an opaque white sheet."""
    if image.mode in ("RGBA", "LA") or (image.mode == "P" and "transparency" in image.info):
        rgba = image.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")
    return image


def _bound_display_copy(image: Image.Image, max_edge: int = MAX_DISPLAY_EDGE_PX) -> Image.Image:
    """Return a bounded RGB display copy without inflating memory usage."""
    rgb = image.convert("RGB") if image.mode != "RGB" else image.copy()
    if max(rgb.size) > max_edge:
        rgb.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
    return rgb


def validate_uploaded_bytes(
    raw_bytes: bytes | bytearray | memoryview,
    filename: str,
    *,
    max_bytes: int = MAX_UPLOAD_BYTES,
) -> ValidatedInputImage:
    """Validate an uploaded PNG/JPG/JPEG entirely in memory and return a clean Pillow image."""
    clean_name = Path(filename or "upload").name
    suffix = Path(clean_name).suffix.lower().lstrip(".")
    if suffix not in SUPPORTED_UPLOAD_EXTENSIONS:
        allowed = ", ".join(f".{ext}" for ext in SUPPORTED_UPLOAD_EXTENSIONS)
        raise UploadValidationError(
            f"Unsupported file type '.{suffix or 'unknown'}'. Upload a {allowed} image."
        )

    payload = bytes(raw_bytes)
    if not payload:
        raise UploadValidationError("The uploaded file is empty.")
    if len(payload) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise UploadValidationError(
            f"File size exceeds the {limit_mb:.1f} MB limit. "
            "Upload a smaller single-character image."
        )

    notes: list[str] = []
    previous_max = Image.MAX_IMAGE_PIXELS
    Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
    try:
        with Image.open(BytesIO(payload)) as probed:
            img_format = (probed.format or "").upper()
            if img_format not in SUPPORTED_PIL_FORMATS:
                raise UploadValidationError(
                    f"File content format '{img_format or 'unknown'}' is not supported. "
                    "Only valid PNG and JPEG images are accepted."
                )
            width, height = probed.size
            if width <= 0 or height <= 0:
                raise UploadValidationError("Uploaded image has invalid zero dimensions.")
            if width * height > MAX_IMAGE_PIXELS:
                raise UploadValidationError(
                    "Image resolution is too large. Crop to a single character before uploading."
                )
            probed.verify()

        with Image.open(BytesIO(payload)) as img:
            img.load()
            original_mode = img.mode
            if getattr(img, "n_frames", 1) > 1:
                notes.append("Animated image detected; only the first frame is analyzed.")
                img.seek(0)
            oriented = ImageOps.exif_transpose(img)
            if oriented.mode in ("RGBA", "LA") or (
                oriented.mode == "P" and "transparency" in oriented.info
            ):
                notes.append("Transparency flattened onto a clean white background.")
                clean = _composite_rgba_on_white(oriented)
            elif oriented.mode == "L":
                clean = oriented.copy()
            else:
                clean = oriented.convert("RGB")
                if original_mode not in ("RGB", "L"):
                    notes.append(f"Converted color mode '{original_mode}' to RGB for processing.")
    except UploadValidationError:
        raise
    except Image.DecompressionBombError as exc:
        raise UploadValidationError("Image exceeds safe pixel limits and was rejected.") from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise UploadValidationError(
            "The file appears corrupted or is not a readable PNG/JPEG image."
        ) from exc
    finally:
        Image.MAX_IMAGE_PIXELS = previous_max

    aspect = max(clean.width / clean.height, clean.height / clean.width)
    if aspect >= 2.8:
        notes.append(
            "Wide or tall aspect ratio detected. InkVision recognizes one isolated character "
            "at a time; consider cropping tightly around a single glyph."
        )
    if min(clean.width, clean.height) < 16:
        notes.append(
            "Very low resolution (<16 px). Thin strokes may blur when normalized to 28x28."
        )

    return ValidatedInputImage(
        image=clean,
        source_kind="upload",
        filename=clean_name,
        image_format=img_format,
        original_mode=original_mode,
        width=clean.width,
        height=clean.height,
        size_bytes=len(payload),
        notes=tuple(notes),
    )


def decode_canvas_data_url(
    data_url: str | None,
    *,
    max_chars: int = MAX_CANVAS_DATA_URL_CHARS,
) -> ValidatedInputImage:
    """Decode an HTML5 canvas PNG data URL strictly in memory."""
    if not data_url or not isinstance(data_url, str):
        raise CanvasDecodeError("Draw a character on the canvas before recognizing.")
    if not data_url.startswith(_DATA_URL_PREFIX):
        raise CanvasDecodeError("Canvas export did not provide a valid PNG data payload.")
    if len(data_url) > max_chars:
        raise CanvasDecodeError("Canvas image payload exceeds the allowed size limit.")

    b64_part = data_url[len(_DATA_URL_PREFIX) :]
    if not b64_part:
        raise CanvasDecodeError("Canvas image payload is empty.")

    try:
        raw_bytes = base64.b64decode(b64_part, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise CanvasDecodeError("Canvas PNG payload could not be decoded.") from exc

    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        raise CanvasDecodeError("Canvas PNG exceeds the allowed memory limit.")

    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            if (img.format or "").upper() != "PNG":
                raise CanvasDecodeError("Canvas export must be a PNG image.")
            img.load()
            original_mode = img.mode
            if img.width <= 0 or img.height <= 0:
                raise CanvasDecodeError("Canvas dimensions must be positive.")
            if img.width * img.height > MAX_IMAGE_PIXELS:
                raise CanvasDecodeError("Canvas image dimensions exceed safe limits.")
            composited = _composite_rgba_on_white(img).convert("L")
    except CanvasDecodeError:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise CanvasDecodeError("Canvas image data is corrupted or unreadable.") from exc

    return ValidatedInputImage(
        image=composited,
        source_kind="canvas",
        filename="canvas_drawing.png",
        image_format="PNG",
        original_mode=original_mode,
        width=composited.width,
        height=composited.height,
        size_bytes=len(raw_bytes),
    )


def prepare_analysis_views(
    image: Image.Image,
    preprocessor: ImagePreprocessor,
) -> AnalysisViews:
    """Compute display previews once using the shared preprocessing helpers.

    Calls the exact shared functions behind ``ImagePreprocessor.adapt_user_image``
    and ``preprocess_for_inference(..., already_canonical=True)`` so images are
    decoded and resized only once while staying bit-for-bit identical to inference.
    """
    gray = load_grayscale_image(image)
    if preprocessor.config.invert_light_background:
        adapted_polarity = adapt_polarity_to_emnist(gray)
        polarity_inverted = not np.array_equal(adapted_polarity, gray)
    else:
        adapted_polarity = gray
        polarity_inverted = False

    adapted_28 = crop_and_center_resize(
        adapted_polarity,
        output_size=preprocessor.config.image_size,
        content_box=preprocessor.config.canvas_content_box,
        foreground_threshold=preprocessor.config.crop_foreground_threshold,
    )
    tensor_nchw = preprocessor.preprocess_for_inference(adapted_28, already_canonical=True)
    cutoff = preprocessor.config.crop_foreground_threshold * 255.0
    active_pixels = int(np.count_nonzero(adapted_28 > cutoff))
    total_pixels = int(adapted_28.size)

    return AnalysisViews(
        original_preview=_bound_display_copy(image),
        adapted_28_uint8=adapted_28,
        tensor_nchw=tensor_nchw,
        polarity_inverted=polarity_inverted,
        active_pixel_count=active_pixels,
        active_fraction=active_pixels / max(1, total_pixels),
        tensor_min=float(tensor_nchw.min()),
        tensor_max=float(tensor_nchw.max()),
        normalization_mode=preprocessor.config.normalization.mode,
    )


def render_tensor_heatmap_image(tensor_2d: np.ndarray, *, scale: int = 8) -> Image.Image:
    """Render a normalized ``28x28`` float32 frame with a crisp Prussian-ink ramp."""
    arr = np.clip(np.asarray(tensor_2d, dtype=np.float32), 0.0, 1.0)
    rgb = np.empty((*arr.shape, 3), dtype=np.uint8)
    for channel in range(3):
        rgb[:, :, channel] = np.clip(
            np.rint(np.interp(arr, _TENSOR_RAMP_STOPS, _TENSOR_RAMP_RGB[:, channel])),
            0,
            255,
        ).astype(np.uint8)
    pil = Image.fromarray(rgb, mode="RGB")
    return pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)


def render_emnist_preview_image(adapted_28_uint8: np.ndarray, *, scale: int = 8) -> Image.Image:
    """Upscale the exact ``28x28`` uint8 bitmap using nearest-neighbor pixels (zero blur)."""
    pil = Image.fromarray(np.asarray(adapted_28_uint8, dtype=np.uint8), mode="L")
    return pil.resize((pil.width * scale, pil.height * scale), Image.Resampling.NEAREST)
