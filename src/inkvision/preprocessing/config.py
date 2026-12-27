"""Configuration and versioning metadata for InkVision image preprocessing."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from inkvision.exceptions import ConfigurationError

PREPROCESSING_VERSION = "1.0.0"
CANONICAL_IMAGE_SIZE: tuple[int, int] = (28, 28)
CANONICAL_CHANNELS = 1
FLATTENED_FEATURES = CANONICAL_IMAGE_SIZE[0] * CANONICAL_IMAGE_SIZE[1]
VALID_NORMALIZATION_MODES: tuple[str, ...] = ("unit_scale", "standardize")


def _is_finite_real(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class NormalizationConfig:
    """Deterministic pixel normalization settings shared by training and inference.

    Default ``unit_scale`` maps ``uint8`` ``[0, 255]`` to ``float32`` ``[0.0, 1.0]``
    with no dependence on validation or test statistics. Optional ``standardize``
    mode applies ``(x / 255.0 - mean) / std`` using statistics computed strictly
    from the training partition.
    """

    mode: str = "unit_scale"
    mean: float | None = None
    std: float | None = None
    dtype: str = "float32"

    def __post_init__(self) -> None:
        if self.mode not in VALID_NORMALIZATION_MODES:
            raise ConfigurationError(
                f"Unsupported normalization mode {self.mode!r}; "
                f"expected one of {VALID_NORMALIZATION_MODES}."
            )
        if self.dtype != "float32":
            raise ConfigurationError(f"Only 'float32' is supported, got {self.dtype!r}.")
        if self.mode == "standardize":
            if not _is_finite_real(self.mean):
                raise ConfigurationError("standardize mode requires a finite float mean.")
            if not _is_finite_real(self.std) or self.std <= 0:  # type: ignore[operator]
                raise ConfigurationError("standardize mode requires a positive finite float std.")
        elif self.mean is not None or self.std is not None:
            raise ConfigurationError("mean and std must be None when mode='unit_scale'.")

    def to_dict(self) -> dict[str, object]:
        return {
            "mode": self.mode,
            "mean": self.mean,
            "std": self.std,
            "dtype": self.dtype,
            "expected_input_range": [0, 255],
            "expected_output_range": [0.0, 1.0] if self.mode == "unit_scale" else "z-score",
        }


@dataclass(frozen=True)
class AugmentationConfig:
    """Conservative, identity-preserving augmentation settings for training only.

    Disabled by default until justified experimentally. Flips and large rotations
    are disallowed because they can turn characters into different classes
    (e.g., ``6``/``9``, ``b``/``d``, ``p``/``q``, ``M``/``W``, ``N``/``Z``).
    """

    enabled: bool = False
    max_rotation_deg: float = 8.0
    max_translate_frac: float = 0.08
    scale_range: tuple[float, float] = (0.92, 1.08)
    gaussian_noise_std: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.enabled, bool):
            raise ConfigurationError("enabled must be a boolean.")
        if not _is_finite_real(self.max_rotation_deg) or not (0.0 <= self.max_rotation_deg <= 15.0):
            raise ConfigurationError("max_rotation_deg must be within [0.0, 15.0].")
        if not _is_finite_real(self.max_translate_frac) or not (
            0.0 <= self.max_translate_frac <= 0.15
        ):
            raise ConfigurationError("max_translate_frac must be within [0.0, 0.15].")
        if (
            len(self.scale_range) != 2
            or not _is_finite_real(self.scale_range[0])
            or not _is_finite_real(self.scale_range[1])
            or not (0.75 <= self.scale_range[0] <= self.scale_range[1] <= 1.25)
        ):
            raise ConfigurationError("scale_range must satisfy 0.75 <= min <= max <= 1.25.")
        if not _is_finite_real(self.gaussian_noise_std) or not (
            0.0 <= self.gaussian_noise_std <= 0.1
        ):
            raise ConfigurationError("gaussian_noise_std must be within [0.0, 0.1].")

    def to_dict(self) -> dict[str, object]:
        return {
            "enabled": self.enabled,
            "max_rotation_deg": self.max_rotation_deg,
            "max_translate_frac": self.max_translate_frac,
            "scale_range": list(self.scale_range),
            "gaussian_noise_std": self.gaussian_noise_std,
            "horizontal_flip": False,
            "vertical_flip": False,
        }


@dataclass(frozen=True)
class PreprocessingConfig:
    """Top-level immutable preprocessing specification stored in manifests."""

    version: str = PREPROCESSING_VERSION
    image_size: tuple[int, int] = CANONICAL_IMAGE_SIZE
    channels: int = CANONICAL_CHANNELS
    normalization: NormalizationConfig = field(default_factory=NormalizationConfig)
    augmentation: AugmentationConfig = field(default_factory=AugmentationConfig)
    canvas_content_box: int = 20
    invert_light_background: bool = True
    crop_foreground_threshold: float = 0.08

    def __post_init__(self) -> None:
        if self.image_size != CANONICAL_IMAGE_SIZE:
            raise ConfigurationError(
                f"InkVision requires canonical image_size={CANONICAL_IMAGE_SIZE}, "
                f"got {self.image_size}."
            )
        if self.channels != CANONICAL_CHANNELS:
            raise ConfigurationError(
                f"InkVision requires channels={CANONICAL_CHANNELS}, got {self.channels}."
            )
        if (
            isinstance(self.canvas_content_box, bool)
            or not isinstance(self.canvas_content_box, int)
            or not (8 <= self.canvas_content_box <= self.image_size[0])
        ):
            raise ConfigurationError("canvas_content_box must be an integer in [8, 28].")
        if not _is_finite_real(self.crop_foreground_threshold) or not (
            0.0 <= self.crop_foreground_threshold < 1.0
        ):
            raise ConfigurationError("crop_foreground_threshold must be in [0.0, 1.0).")

    def to_dict(self) -> dict[str, object]:
        return {
            "version": self.version,
            "image_size": list(self.image_size),
            "channels": self.channels,
            "tensor_layout": "(N, 1, 28, 28)",
            "flattened_features": FLATTENED_FEATURES,
            "canvas_content_box": self.canvas_content_box,
            "invert_light_background": self.invert_light_background,
            "crop_foreground_threshold": self.crop_foreground_threshold,
            "normalization": self.normalization.to_dict(),
            "augmentation": self.augmentation.to_dict(),
        }
