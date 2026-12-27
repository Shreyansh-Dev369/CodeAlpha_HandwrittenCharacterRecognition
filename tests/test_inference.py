"""Synthetic unit tests for the decoupled InkVisionPredictor inference interface."""

from __future__ import annotations

import ast
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inkvision.exceptions import ArtifactError, ConfigurationError
from inkvision.inference.schemas import format_readable_character_name
from inkvision.preprocessing.pipeline import ImagePreprocessor


def _build_synthetic_artifact(artifact_dir: Path, *, with_calibration: bool = True) -> None:
    import torch

    from inkvision.models.cnn import (
        BEST_CHECKPOINT_FILENAME,
        MODEL_METADATA_FILENAME,
        CNNArchitectureConfig,
        build_cnn_model,
        save_cnn_checkpoint,
        save_cnn_metadata_json,
    )

    torch.manual_seed(7)
    records = [
        {"class_index": 0, "ascii_code": 48, "character": "0", "group": "digit"},
        {"class_index": 1, "ascii_code": 49, "character": "1", "group": "digit"},
        {"class_index": 2, "ascii_code": 79, "character": "O", "group": "uppercase"},
        {"class_index": 3, "ascii_code": 67, "character": "C", "group": "uppercase"},
        {"class_index": 4, "ascii_code": 111, "character": "o", "group": "lowercase"},
        {"class_index": 5, "ascii_code": 99, "character": "c", "group": "lowercase"},
    ]
    arch = CNNArchitectureConfig(num_classes=6, channels=(8, 16, 32), head_dim=32)
    model = build_cnn_model(arch)
    prep = ImagePreprocessor()
    ckpt_path, ckpt_sha = save_cnn_checkpoint(
        artifact_dir / BEST_CHECKPOINT_FILENAME,
        model=model,
        epoch=1,
        best_metric=0.5,
        best_metric_name="macro_f1",
        arch_config=arch,
        train_config_dict={"run_id": "synth"},
        preprocessing_metadata=prep.metadata(),
        class_records=records,
        history=[],
    )
    save_cnn_metadata_json(
        artifact_dir / MODEL_METADATA_FILENAME,
        checkpoint_path=ckpt_path,
        checkpoint_sha256=ckpt_sha,
        model=model,
        epoch=1,
        best_metric=0.5,
        best_metric_name="macro_f1",
        arch_config=arch,
        train_config_dict={"run_id": "synth"},
        preprocessing_metadata=prep.metadata(),
        class_records=records,
        val_metrics_summary={"accuracy": 0.5, "macro_f1": 0.5},
        dataset_manifest=None,
        split_metadata=None,
        software_environment={"packages": {"torch": str(torch.__version__)}},
        device_info={"device_type": "cpu"},
    )
    if with_calibration:
        (artifact_dir / "calibration.json").write_text(
            json.dumps(
                {
                    "method": "temperature_scaling_nll_bounded",
                    "fitted_on_split": "val",
                    "checkpoint_sha256": ckpt_sha,
                    "temperature": 1.25,
                }
            ),
            encoding="utf-8",
        )


def test_format_readable_character_name() -> None:
    assert format_readable_character_name("0", "digit") == "digit '0'"
    assert format_readable_character_name("O", "uppercase") == "uppercase 'O'"
    assert format_readable_character_name("o", "lowercase") == "lowercase 'o'"


def test_predictor_single_batch_determinism_and_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from inkvision.inference import (
        clear_predictor_cache,
        get_default_predictor,
    )

    art_dir = tmp_path / "model"
    _build_synthetic_artifact(art_dir, with_calibration=True)
    clear_predictor_cache()

    pred_a = get_default_predictor(art_dir, device="cpu", num_threads=2, use_channels_last=True)
    pred_b = get_default_predictor(art_dir, device="cpu", num_threads=2, use_channels_last=True)
    assert pred_a is pred_b
    assert pred_a.calibrated is True
    assert pred_a.temperature == pytest.approx(1.25)
    assert pred_a.get_model_info()["num_classes"] == 6

    # Synthetic white-on-black canonical glyph & blank image.
    glyph = np.zeros((28, 28), dtype=np.uint8)
    glyph[6:22, 11:17] = 240
    blank = np.zeros((28, 28), dtype=np.uint8)

    r1 = pred_a.predict(Image.fromarray(glyph, mode="L"), already_canonical=True, top_k=5)
    r2 = pred_a.predict(glyph, already_canonical=True, top_k=5)
    assert r1.predicted_class == r2.predicted_class
    assert r1.confidence == pytest.approx(r2.confidence, abs=1e-6)
    assert len(r1.top_k) == 5
    assert r1.top_k[0].rank == 1
    assert r1.top_k[0].calibrated is True
    assert r1.top_k[0].readable_name.startswith(("digit", "uppercase", "lowercase"))
    assert all(
        r1.top_k[i].confidence >= r1.top_k[i + 1].confidence for i in range(len(r1.top_k) - 1)
    )
    assert r1.is_blank_input is False
    assert r1.to_dict()["predicted_character"] == r1.predicted_character

    batch_res = pred_a.predict_batch([glyph, blank], already_canonical=True, top_k=5)
    assert len(batch_res) == 2
    assert batch_res[0].predicted_class == r1.predicted_class
    assert batch_res[0].confidence == pytest.approx(r1.confidence, abs=1e-5)
    assert batch_res[1].is_blank_input is True

    # Verify preprocessing parity with ImagePreprocessor directly.
    prep = ImagePreprocessor()
    nchw = prep.preprocess_for_inference(glyph, already_canonical=True)
    with torch.no_grad():
        logits = pred_a.model(torch.from_numpy(nchw).to(memory_format=torch.channels_last))
        probs = torch.softmax(logits / 1.25, dim=1)[0].numpy()
    assert r1.predicted_class == int(np.argmax(probs))
    assert r1.confidence == pytest.approx(float(probs.max()), abs=1e-5)

    # Confirm inference predictor module has zero imports of training or sklearn code.
    pred_src = Path("src/inkvision/inference/predictor.py").read_text(encoding="utf-8")
    tree = ast.parse(pred_src)
    imported_modules = [
        node.module or "" for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)
    ] + [
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    ]
    assert not any("training" in m or "sklearn" in m or "joblib" in m for m in imported_modules)
    clear_predictor_cache()


def test_predictor_invalid_inputs_and_integrity_checks(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from inkvision.inference import InkVisionPredictor

    art_dir = tmp_path / "model"
    _build_synthetic_artifact(art_dir, with_calibration=False)
    predictor = InkVisionPredictor.from_artifact_dir(art_dir, device="cpu", verify_checksum=True)
    assert predictor.calibrated is False
    assert predictor.temperature == 1.0

    with pytest.raises(ConfigurationError):
        predictor.predict(None)  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError):
        predictor.predict("")
    with pytest.raises(ConfigurationError):
        predictor.predict(tmp_path / "missing.png")
    corrupt_img = tmp_path / "corrupt.png"
    corrupt_img.write_bytes(b"not a png")
    with pytest.raises(ConfigurationError):
        predictor.predict(corrupt_img)
    with pytest.raises(ConfigurationError):
        predictor.predict(np.zeros((10, 10), dtype=np.uint8), already_canonical=True)
    with pytest.raises(ConfigurationError):
        predictor.predict_batch([])
    with pytest.raises(ConfigurationError):
        predictor.predict(np.zeros((28, 28), dtype=np.uint8), top_k=0)

    # Tampered checkpoint checksum rejected.
    tampered = tmp_path / "tampered"
    tampered.mkdir()
    for name in ("best_checkpoint.pt", "model_metadata.json"):
        (tampered / name).write_bytes((art_dir / name).read_bytes())
    raw = bytearray((tampered / "best_checkpoint.pt").read_bytes())
    raw[-1] ^= 0xFF
    (tampered / "best_checkpoint.pt").write_bytes(bytes(raw))
    with pytest.raises(ArtifactError, match="checksum"):
        InkVisionPredictor.from_artifact_dir(tampered, verify_checksum=True)

    # Calibration fitted on test split is rejected.
    bad_cal = tmp_path / "bad_cal.json"
    ckpt_sha = hashlib.sha256((art_dir / "best_checkpoint.pt").read_bytes()).hexdigest()
    bad_cal.write_text(
        json.dumps(
            {
                "fitted_on_split": "test",
                "checkpoint_sha256": ckpt_sha,
                "temperature": 1.2,
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ArtifactError, match="val"):
        InkVisionPredictor.from_artifact_dir(art_dir, calibration_path=bad_cal)

    # Missing model directory rejected cleanly.
    with pytest.raises(ArtifactError, match="does not exist"):
        InkVisionPredictor.from_artifact_dir(tmp_path / "nonexistent")
