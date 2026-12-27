"""Unit tests for InkVision Streamlit app logic (CI-safe without Streamlit installed)."""

from __future__ import annotations

import base64
from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from app.config import MAX_UPLOAD_BYTES, format_bytes, load_evaluation_snapshot, resolve_model_dir
from app.errors import CanvasDecodeError, ModelUnavailableError, UploadValidationError
from app.image_io import (
    decode_canvas_data_url,
    prepare_analysis_views,
    render_emnist_preview_image,
    render_tensor_heatmap_image,
    validate_uploaded_bytes,
)
from app.service import (
    build_model_status,
    build_top_k_display_data,
    detect_ambiguity_notice,
    run_recognition,
)
from PIL import Image, ImageDraw

from inkvision.inference.schemas import PredictionCandidate, PredictionResult
from inkvision.preprocessing.pipeline import ImagePreprocessor


def _png_bytes(
    mode: str = "L", size: tuple[int, int] = (120, 120), draw_glyph: bool = True
) -> bytes:
    bg = 255 if mode in ("L", "RGB") else (255, 255, 255, 255)
    fg = 0 if mode == "L" else (18, 20, 23) if mode == "RGB" else (18, 20, 23, 255)
    img = Image.new(mode, size, bg)
    if draw_glyph:
        draw = ImageDraw.Draw(img)
        draw.line((30, 20, 90, 20), fill=fg, width=10)
        draw.line((60, 20, 60, 100), fill=fg, width=10)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _jpeg_bytes(mode: str = "RGB", size: tuple[int, int] = (140, 140)) -> bytes:
    bg = 255 if mode == "L" else (250, 248, 244)
    fg = 0 if mode == "L" else (20, 20, 24)
    img = Image.new(mode, size, bg)
    draw = ImageDraw.Draw(img)
    draw.ellipse((35, 25, 105, 115), outline=fg, width=10)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=92)
    return buf.getvalue()


def _make_sample_result(
    chars: list[tuple[int, str, str, float]],
    *,
    is_blank: bool = False,
    calibrated: bool = True,
) -> PredictionResult:
    candidates = tuple(
        PredictionCandidate(
            rank=i + 1,
            class_index=idx,
            character=ch,
            readable_name=f"{grp} '{ch}'",
            group=grp,
            confidence=prob,
            calibrated=calibrated,
        )
        for i, (idx, ch, grp, prob) in enumerate(chars)
    )
    top1 = candidates[0]
    return PredictionResult(
        predicted_class=top1.class_index,
        predicted_character=top1.character,
        predicted_readable_name=top1.readable_name,
        predicted_group=top1.group,
        confidence=top1.confidence,
        calibrated=calibrated,
        temperature=0.995929,
        top_k=candidates,
        latency_ms=0.72,
        is_blank_input=is_blank,
        model_name="InkVisionCNN",
        model_version="1.0.0",
    )


def test_validate_uploaded_bytes_supported_modes() -> None:
    png_l = validate_uploaded_bytes(_png_bytes("L"), "char_T.png")
    assert png_l.image_format == "PNG"
    assert png_l.original_mode == "L"
    assert png_l.source_kind == "upload"
    assert png_l.image.size == (120, 120)

    png_rgb = validate_uploaded_bytes(_png_bytes("RGB"), "char_T_rgb.PNG")
    assert png_rgb.image_format == "PNG"
    assert png_rgb.original_mode == "RGB"

    png_rgba = validate_uploaded_bytes(_png_bytes("RGBA"), "alpha.png")
    assert png_rgba.image_format == "PNG"
    assert png_rgba.image.mode == "RGB"
    assert any("Transparency" in note for note in png_rgba.notes)

    jpg_rgb = validate_uploaded_bytes(_jpeg_bytes("RGB"), "zero.jpg")
    assert jpg_rgb.image_format == "JPEG"
    jpg_l = validate_uploaded_bytes(_jpeg_bytes("L"), "zero_gray.jpeg")
    assert jpg_l.image_format == "JPEG"
    assert jpg_l.original_mode == "L"


def test_validate_uploaded_bytes_rejects_invalid_inputs() -> None:
    with pytest.raises(UploadValidationError, match="Unsupported file type"):
        validate_uploaded_bytes(b"RIFF...", "sketch.webp")
    with pytest.raises(UploadValidationError, match="Unsupported file type"):
        validate_uploaded_bytes(b"GIF89a", "anim.gif")
    with pytest.raises(UploadValidationError, match="empty"):
        validate_uploaded_bytes(b"", "empty.png")
    with pytest.raises(UploadValidationError, match="limit"):
        validate_uploaded_bytes(
            b"x" * (MAX_UPLOAD_BYTES + 1), "huge.png", max_bytes=MAX_UPLOAD_BYTES
        )
    with pytest.raises(UploadValidationError, match=r"corrupted|not supported"):
        validate_uploaded_bytes(b"not-actually-a-png", "fake.png")
    # Valid JPEG bytes disguised as .png should still pass format whitelist? Wait: JPEG is allowed,
    # test BMP bytes disguised as .png which MUST be rejected.
    bmp_buf = BytesIO()
    Image.new("RGB", (32, 32), (255, 255, 255)).save(bmp_buf, format="BMP")
    with pytest.raises(UploadValidationError, match="not supported"):
        validate_uploaded_bytes(bmp_buf.getvalue(), "disguised.png")


def test_decode_canvas_data_url_valid_and_invalid() -> None:
    raw = _png_bytes("RGBA", size=(280, 280))
    encoded = base64.b64encode(raw).decode("ascii")
    decoded = decode_canvas_data_url(f"data:image/png;base64,{encoded}")
    assert decoded.source_kind == "canvas"
    assert decoded.image_format == "PNG"
    assert decoded.image.mode == "L"
    assert decoded.width == 280 and decoded.height == 280

    with pytest.raises(CanvasDecodeError):
        decode_canvas_data_url("")
    with pytest.raises(CanvasDecodeError):
        decode_canvas_data_url(None)
    with pytest.raises(CanvasDecodeError, match="PNG"):
        decode_canvas_data_url("data:image/jpeg;base64,abc=")
    with pytest.raises(CanvasDecodeError, match="decoded"):
        decode_canvas_data_url("data:image/png;base64,!!!not-base64!!!")
    bad_png = base64.b64encode(b"corrupt").decode("ascii")
    with pytest.raises(CanvasDecodeError, match="corrupted"):
        decode_canvas_data_url(f"data:image/png;base64,{bad_png}")


def test_prepare_analysis_views_exact_preprocessing_parity() -> None:
    prep = ImagePreprocessor()
    img_light = Image.open(BytesIO(_png_bytes("L", size=(280, 280))))
    views = prepare_analysis_views(img_light, prep)

    # Bit-for-bit parity with ImagePreprocessor.preprocess_for_inference(source)
    direct = prep.preprocess_for_inference(img_light, already_canonical=False)
    np.testing.assert_array_equal(views.tensor_nchw, direct)
    assert views.polarity_inverted is True
    assert views.adapted_28_uint8.shape == (28, 28)
    assert views.tensor_nchw.shape == (1, 1, 28, 28)
    assert views.active_pixel_count > 0
    assert 0.0 <= views.tensor_min <= views.tensor_max <= 1.0

    # Dark-background image should NOT invert polarity.
    dark = Image.new("L", (28, 28), 0)
    dark_draw = ImageDraw.Draw(dark)
    dark_draw.line((8, 6, 20, 22), fill=240, width=3)
    dark_views = prepare_analysis_views(dark, prep)
    assert dark_views.polarity_inverted is False
    np.testing.assert_array_equal(
        dark_views.tensor_nchw, prep.preprocess_for_inference(dark, already_canonical=False)
    )

    # Preview renderers upscale crisply with nearest-neighbor factor.
    emnist_img = render_emnist_preview_image(views.adapted_28_uint8, scale=8)
    heat_img = render_tensor_heatmap_image(views.tensor_nchw[0, 0], scale=8)
    assert emnist_img.size == (224, 224) and emnist_img.mode == "L"
    assert heat_img.size == (224, 224) and heat_img.mode == "RGB"


def test_top_k_display_data_and_ambiguity_notices() -> None:
    res_case = _make_sample_result(
        [
            (24, "O", "uppercase", 0.52),
            (50, "o", "lowercase", 0.31),
            (0, "0", "digit", 0.14),
            (13, "D", "uppercase", 0.02),
            (26, "Q", "uppercase", 0.01),
        ]
    )
    rows = build_top_k_display_data(res_case)
    assert len(rows) == 5
    assert rows[0].is_top1 is True and rows[0].rank_tag == "TOP-01"
    assert rows[0].pct_label == "52.0%"
    assert rows[1].is_top1 is False and rows[1].readable_name == "lowercase 'o'"

    notice_case = detect_ambiguity_notice(res_case)
    assert notice_case is not None and "Case ambiguity" in notice_case.title

    res_lookalike = _make_sample_result(
        [
            (1, "1", "digit", 0.62),
            (47, "l", "lowercase", 0.28),
            (18, "I", "uppercase", 0.08),
        ]
    )
    notice_look = detect_ambiguity_notice(res_lookalike)
    assert notice_look is not None and "1 / I / l" in notice_look.title

    res_low = _make_sample_result(
        [
            (10, "A", "uppercase", 0.38),
            (17, "H", "uppercase", 0.25),
        ]
    )
    notice_low = detect_ambiguity_notice(res_low)
    assert notice_low is not None and notice_low.level == "warning"

    res_blank = _make_sample_result([(0, "0", "digit", 0.1)], is_blank=True)
    notice_blank = detect_ambiguity_notice(res_blank)
    assert notice_blank is not None and "No ink" in notice_blank.title

    res_clear = _make_sample_result([(3, "3", "digit", 0.99), (11, "B", "uppercase", 0.005)])
    assert detect_ambiguity_notice(res_clear) is None


def test_config_helpers_and_unavailable_model_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert format_bytes(512) == "512 B"
    assert format_bytes(2048) == "2.0 KB"
    assert format_bytes(1_031_221) == "1.03 MB"
    assert format_bytes(None) == "Unavailable"

    monkeypatch.setenv("INKVISION_MODEL_DIR", str(tmp_path / "custom_model"))
    assert resolve_model_dir() == (tmp_path / "custom_model").resolve()

    snapshot = load_evaluation_snapshot()
    assert snapshot.metrics["test_samples"] == 116_323
    assert len(snapshot.comparison_rows) >= 2

    status = build_model_status(None, model_dir=tmp_path / "missing")
    assert status.ready is False
    validated = validate_uploaded_bytes(_png_bytes("L"), "sample.png")
    with pytest.raises(ModelUnavailableError):
        run_recognition(None, validated)


def test_compact_html_eliminates_commonmark_indentation() -> None:
    pytest.importorskip("streamlit")
    from app.theme import compact_html

    raw = """
        <div class="iv-plate">
            <div class="iv-rank-row">
                <span>TOP-01</span>
            </div>

            <tr><td>cnn</td></tr>
        </div>
    """
    compacted = compact_html(raw)
    assert all(not line.startswith(" ") for line in compacted.splitlines())
    assert "" not in compacted.splitlines()
    assert "<span>TOP-01</span>" in compacted
    assert "<tr><td>cnn</td></tr>" in compacted
