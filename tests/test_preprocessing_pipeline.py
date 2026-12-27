"""Unit tests for shared image preprocessing, normalization, and train-serve parity."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image, ImageDraw

from inkvision.exceptions import ConfigurationError
from inkvision.preprocessing import (
    CANONICAL_IMAGE_SIZE,
    FLATTENED_FEATURES,
    PREPROCESSING_VERSION,
    ImagePreprocessor,
    NormalizationConfig,
    PreprocessingConfig,
    adapt_polarity_to_emnist,
    crop_and_center_resize,
    ensure_grayscale_uint8,
    fit_train_normalization_stats,
    validate_canonical_image_array,
)


def _draw_asymmetric_glyph(size: int = 128, *, dark_on_light: bool = False) -> Image.Image:
    bg = 255 if dark_on_light else 0
    fg = 0 if dark_on_light else 255
    img = Image.new("L", (size, size), color=bg)
    draw = ImageDraw.Draw(img)
    # Draw an asymmetric 'F' stroke so orientation and polarity are unmistakable.
    draw.rectangle([28, 20, 42, 108], fill=fg)
    draw.rectangle([28, 20, 96, 34], fill=fg)
    draw.rectangle([28, 56, 80, 70], fill=fg)
    return img


def test_default_normalization_and_metadata() -> None:
    prep = ImagePreprocessor()
    meta = prep.metadata()
    assert meta["version"] == PREPROCESSING_VERSION
    assert meta["tensor_layout"] == "(N, 1, 28, 28)"
    assert meta["flattened_features"] == FLATTENED_FEATURES
    assert meta["normalization"]["mode"] == "unit_scale"
    assert meta["augmentation"]["enabled"] is False


def test_unit_scale_and_standardize_normalization() -> None:
    raw = np.array([[0, 128, 255]] * 28, dtype=np.uint8)
    raw = np.pad(raw, ((0, 0), (0, 25)), mode="constant")

    unit_prep = ImagePreprocessor()
    out_unit = unit_prep.preprocess_dataset_image(raw)
    assert out_unit.shape == (1, 28, 28)
    assert out_unit.dtype == np.float32
    assert float(out_unit.min()) == pytest.approx(0.0)
    assert float(out_unit.max()) == pytest.approx(1.0)
    assert float(out_unit[0, 0, 1]) == pytest.approx(128.0 / 255.0)

    mean, std = fit_train_normalization_stats([np.stack([raw, raw])])
    std_cfg = PreprocessingConfig(
        normalization=NormalizationConfig(mode="standardize", mean=mean, std=std)
    )
    std_prep = ImagePreprocessor(std_cfg)
    out_std = std_prep.preprocess_dataset_image(raw)
    assert float(out_std.mean()) == pytest.approx(0.0, abs=1e-5)
    assert float(out_std.std()) == pytest.approx(1.0, abs=1e-5)


def test_validation_rejects_bad_shapes_and_nans() -> None:
    with pytest.raises(ConfigurationError, match="spatial size"):
        validate_canonical_image_array(np.zeros((32, 32), dtype=np.uint8), expected_ndim=2)
    with pytest.raises(ConfigurationError, match="single channel"):
        validate_canonical_image_array(np.zeros((2, 3, 28, 28), dtype=np.float32))
    bad = np.zeros((28, 28), dtype=np.float32)
    bad[0, 0] = float("nan")
    with pytest.raises(ConfigurationError, match="NaN"):
        validate_canonical_image_array(bad)


def test_orientation_consistency_in_dataset_preprocessing() -> None:
    upright = np.zeros((28, 28), dtype=np.uint8)
    upright[4:20, 6:9] = 255
    upright[4:7, 6:18] = 255
    raw_idx = upright.T.copy()

    prep = ImagePreprocessor()
    from_raw = prep.preprocess_dataset_image(raw_idx, apply_orientation=True)
    from_upright = prep.preprocess_dataset_image(upright, apply_orientation=False)
    assert np.array_equal(from_raw, from_upright)


def test_user_image_polarity_crop_and_blank_handling() -> None:
    dark_on_light = _draw_asymmetric_glyph(128, dark_on_light=True)
    bright_on_dark = _draw_asymmetric_glyph(128, dark_on_light=False)

    gray_light = ensure_grayscale_uint8(dark_on_light)
    adapted_light = adapt_polarity_to_emnist(gray_light)
    assert np.array_equal(adapted_light, ensure_grayscale_uint8(bright_on_dark))

    cropped = crop_and_center_resize(adapted_light)
    assert cropped.shape == CANONICAL_IMAGE_SIZE
    assert cropped.dtype == np.uint8
    assert cropped.max() > 200
    assert float(cropped[0, :].max()) == 0.0  # centered margin preserved

    blank = np.zeros((64, 64), dtype=np.uint8)
    assert crop_and_center_resize(blank).sum() == 0


def test_train_and_inference_parity_and_rgba() -> None:
    prep = ImagePreprocessor()
    canonical = np.asarray(_draw_asymmetric_glyph(28, dark_on_light=False), dtype=np.uint8)

    ds_out = prep.preprocess_dataset_image(canonical)
    inf_out = prep.preprocess_for_inference(canonical, already_canonical=True)
    assert inf_out.shape == (1, 1, 28, 28)
    assert np.array_equal(ds_out, inf_out[0])

    # Transparent RGBA drawing (black stroke on transparent background) should adapt cleanly.
    rgba = Image.new("RGBA", (64, 64), (0, 0, 0, 0))
    draw = ImageDraw.Draw(rgba)
    draw.rectangle([20, 12, 30, 52], fill=(0, 0, 0, 255))
    rgba_out = prep.preprocess_for_inference(rgba)
    assert rgba_out.shape == (1, 1, 28, 28)
    assert float(rgba_out.max()) > 0.5
    assert float(rgba_out[0, 0, 0, 0]) == 0.0  # dark background border


def test_batch_and_flattened_representation() -> None:
    prep = ImagePreprocessor()
    batch = np.zeros((5, 28, 28), dtype=np.uint8)
    batch[:, 10:18, 10:18] = 255

    chw = prep.preprocess_batch(batch, flatten=False)
    flat = prep.preprocess_batch(batch, flatten=True)
    assert chw.shape == (5, 1, 28, 28)
    assert flat.shape == (5, 784)
    assert np.array_equal(prep.flatten_batch(chw), flat)


def test_normalization_and_augmentation_config_validation() -> None:
    with pytest.raises(ConfigurationError):
        NormalizationConfig(mode="standardize", mean=0.5, std=0.0)
    with pytest.raises(ConfigurationError):
        NormalizationConfig(mode="unit_scale", mean=0.1)
    with pytest.raises(ConfigurationError):
        NormalizationConfig(mode="unknown")
    with pytest.raises(ConfigurationError):
        PreprocessingConfig(image_size=(32, 32))
