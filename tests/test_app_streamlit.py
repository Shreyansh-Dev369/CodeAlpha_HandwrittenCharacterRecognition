"""Integration tests for InkVision Streamlit app startup and prediction service."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
import pytest
from app.image_io import validate_uploaded_bytes
from app.service import load_predictor_safely, run_recognition
from PIL import Image, ImageDraw


def _draw_sample_png_bytes(char: str = "3") -> bytes:
    img = Image.new("L", (280, 280), 255)
    draw = ImageDraw.Draw(img)
    if char == "3":
        draw.arc((85, 45, 195, 135), start=210, end=95, fill=10, width=22)
        draw.arc((80, 125, 200, 235), start=255, end=150, fill=10, width=22)
    else:
        draw.line((140, 45, 140, 235), fill=10, width=22)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def test_service_loads_synthetic_model_and_caches(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from tests.test_inference import _build_synthetic_artifact

    from inkvision.inference import clear_predictor_cache

    art_dir = tmp_path / "synth_cnn"
    _build_synthetic_artifact(art_dir, with_calibration=True)
    clear_predictor_cache()

    pred1, status1 = load_predictor_safely(art_dir, num_threads=2)
    pred2, status2 = load_predictor_safely(art_dir, num_threads=2)

    assert status1.ready is True and status2.ready is True
    assert pred1 is not None and pred1 is pred2
    assert status1.calibrated is True
    assert status1.num_classes == 6
    assert status1.checksum_short is not None

    validated = validate_uploaded_bytes(_draw_sample_png_bytes("3"), "digit_3.png")
    response = run_recognition(pred1, validated, top_k=5)
    assert len(response.top_k_rows) == 5
    assert response.analysis.adapted_28_uint8.shape == (28, 28)
    assert response.analysis.tensor_nchw.shape == (1, 1, 28, 28)
    assert response.result.calibrated is True

    # Parity check against calling predictor directly on the same original image.
    direct = pred1.predict(validated.image, already_canonical=False, top_k=5)
    assert response.result.predicted_class == direct.predicted_class
    assert response.result.confidence == pytest.approx(direct.confidence, abs=1e-6)
    np.testing.assert_allclose(
        [r.confidence for r in response.top_k_rows],
        [c.confidence for c in direct.top_k],
        atol=1e-6,
    )
    clear_predictor_cache()


def test_streamlit_apptest_startup_with_synthetic_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    pytest.importorskip("torch")
    from tests.test_inference import _build_synthetic_artifact

    from inkvision.inference import clear_predictor_cache

    art_dir = tmp_path / "apptest_cnn"
    _build_synthetic_artifact(art_dir, with_calibration=True)
    clear_predictor_cache()
    monkeypatch.setenv("INKVISION_MODEL_DIR", str(art_dir))

    app_path = Path("app/streamlit_app.py").resolve()
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=20)
    at.run()

    assert not at.exception
    assert len(at.button) >= 2
    assert any("Recognize Character" in b.label for b in at.button)
    assert any("Reset" in b.label for b in at.button)
    assert len(at.radio) == 1
    assert len(at.tabs) == 4

    # Clicking Recognize with empty canvas should show a helpful validation notice, not crash.
    recognize_btn = next(b for b in at.button if "Recognize Character" in b.label)
    recognize_btn.click().run()
    assert not at.exception
    assert any("Draw a character" in m.value for m in at.markdown)

    # Switching to Upload mode should render cleanly without exceptions.
    at.radio[0].set_value("Upload Image").run()
    assert not at.exception
    clear_predictor_cache()


def test_streamlit_apptest_graceful_missing_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    st_testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setenv("INKVISION_MODEL_DIR", str(tmp_path / "does_not_exist"))

    app_path = Path("app/streamlit_app.py").resolve()
    at = st_testing.AppTest.from_file(str(app_path), default_timeout=20)
    at.run()

    assert not at.exception
    assert any("Model Artifact Unavailable" in m.value for m in at.markdown)
    recognize_btn = next(b for b in at.button if "Recognize Character" in b.label)
    assert recognize_btn.disabled is True
