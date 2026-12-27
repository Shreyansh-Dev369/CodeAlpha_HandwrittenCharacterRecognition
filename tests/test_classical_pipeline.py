"""Unit tests for classical ML training, evaluation, prediction, persistence, and plots."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from inkvision.exceptions import ArtifactError, ConfigurationError
from inkvision.models.classical.config import ClassicalExperimentConfig
from inkvision.models.classical.evaluation import evaluate_model, evaluate_predictions
from inkvision.models.classical.models import build_classical_pipeline
from inkvision.models.classical.persistence import (
    METADATA_FILENAME,
    MODEL_FILENAME,
    load_classical_artifact,
    save_classical_artifact,
    verify_artifact_roundtrip,
)
from inkvision.models.classical.prediction import (
    predict_batches,
    predict_from_features,
    predict_single_image,
)
from inkvision.models.classical.training import train_classical_model
from inkvision.models.classical.visualization import (
    render_confusion_matrix_heatmap,
    render_group_and_error_chart,
    render_model_comparison_chart,
    render_weakest_and_confused_chart,
)
from inkvision.preprocessing.pipeline import ImagePreprocessor


def _synthetic_class_records() -> list[dict[str, object]]:
    # 6 classes spanning digit ('0', '1'), uppercase ('O', 'C'), lowercase ('o', 'c').
    return [
        {"class_index": 0, "ascii_code": 48, "character": "0", "group": "digit"},
        {"class_index": 1, "ascii_code": 49, "character": "1", "group": "digit"},
        {"class_index": 2, "ascii_code": 79, "character": "O", "group": "uppercase"},
        {"class_index": 3, "ascii_code": 67, "character": "C", "group": "uppercase"},
        {"class_index": 4, "ascii_code": 111, "character": "o", "group": "lowercase"},
        {"class_index": 5, "ascii_code": 99, "character": "c", "group": "lowercase"},
    ]


def _make_synthetic_dataset(
    *,
    num_classes: int = 6,
    samples_per_class: int = 16,
    seed: int = 123,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    images = np.zeros((num_classes * samples_per_class, 28, 28), dtype=np.uint8)
    labels = np.empty(num_classes * samples_per_class, dtype=np.int64)
    cursor = 0
    for cls in range(num_classes):
        for _ in range(samples_per_class):
            canvas = rng.integers(0, 15, size=(28, 28), dtype=np.uint8)
            row_start = 2 + (cls * 3) % 18
            col_start = 2 + (cls * 4) % 18
            canvas[row_start : row_start + 6, col_start : col_start + 6] = rng.integers(
                180, 255, size=(6, 6), dtype=np.uint8
            )
            images[cursor] = canvas
            labels[cursor] = cls
            cursor += 1
    return images, labels


@pytest.mark.parametrize(
    ("model_name", "scaler", "params"),
    [
        ("dummy_majority", "none", {"strategy": "most_frequent"}),
        ("logreg_sgd", "none", {"alpha": 1e-3, "average": True}),
        ("logreg_sgd", "standard", {"alpha": 1e-2, "average": True}),
        ("linear_svm_sgd", "none", {"alpha": 1e-3, "average": True}),
        ("logreg_lbfgs", "none", {"C": 1.0, "max_iter": 50}),
        ("linear_svc", "none", {"C": 0.5, "max_iter": 200}),
        (
            "random_forest",
            "none",
            {"n_estimators": 8, "max_depth": 6, "min_samples_leaf": 1, "n_jobs": 1},
        ),
    ],
)
def test_build_train_and_predict_all_models_on_synthetic_data(
    model_name: str,
    scaler: str,
    params: dict[str, object],
) -> None:
    pytest.importorskip("sklearn")
    images, labels = _make_synthetic_dataset(num_classes=6, samples_per_class=12, seed=11)
    cfg = ClassicalExperimentConfig(
        run_id=f"test_{model_name}_{scaler}",
        model_name=model_name,
        hyperparameters=params,
        scaler=scaler,
        val_fraction=0.25,
        seed=42,
        batch_size=16,
        epochs=2,
        num_classes=6,
    )
    pipeline = build_classical_pipeline(cfg)
    assert hasattr(pipeline, "fit") and hasattr(pipeline, "predict")

    result = train_classical_model(images, labels, config=cfg)
    assert result.train_samples_fitted == result.train_samples_total
    assert result.train_samples_total + result.val_samples == labels.size
    assert result.train_duration_seconds >= 0.0

    preds = predict_batches(result.pipeline, images[:10], batch_size=4)
    assert preds.shape == (10,)
    assert preds.dtype == np.int64
    assert int(preds.min()) >= 0 and int(preds.max()) < 6

    single = predict_single_image(
        result.pipeline,
        Image.fromarray(images[0], mode="L"),
        already_canonical=True,
        class_records=_synthetic_class_records(),
        top_k=3,
    )
    assert 0 <= int(single["predicted_class"]) < 6
    assert single["predicted_character"] is not None
    if model_name != "dummy_majority":
        assert len(single["top_k"]) == 3
        assert single["score_type"] in ("probability", "decision_function")


def test_reproducibility_for_same_seed() -> None:
    pytest.importorskip("sklearn")
    images, labels = _make_synthetic_dataset(num_classes=6, samples_per_class=10, seed=5)
    cfg = ClassicalExperimentConfig(
        run_id="repro",
        model_name="logreg_sgd",
        hyperparameters={"alpha": 1e-3, "average": True},
        val_fraction=0.2,
        seed=99,
        batch_size=15,
        epochs=2,
        num_classes=6,
    )
    res_a = train_classical_model(images, labels, config=cfg)
    res_b = train_classical_model(images, labels, config=cfg)

    assert res_a.train_indices_sha256 == res_b.train_indices_sha256
    assert res_a.val_indices_sha256 == res_b.val_indices_sha256
    preds_a = predict_batches(res_a.pipeline, images)
    preds_b = predict_batches(res_b.pipeline, images)
    assert np.array_equal(preds_a, preds_b)


def test_metrics_group_breakdown_and_error_taxonomy() -> None:
    pytest.importorskip("sklearn")
    records = _synthetic_class_records()
    # Indices: 0='0', 1='1', 2='O', 3='C', 4='o', 5='c'
    y_true = np.array([0, 0, 1, 2, 2, 3, 4, 5], dtype=np.int64)
    # Errors:
    #   idx 1: 0 -> 2 ('O') : ambiguous digit-letter
    #   idx 4: 2 ('O') -> 4 ('o') : exact case pair
    #   idx 7: 5 ('c') -> 3 ('C') : exact case pair
    y_pred = np.array([0, 2, 1, 2, 4, 3, 4, 3], dtype=np.int64)

    metrics, cm = evaluate_predictions(y_true, y_pred, records, split_name="val", top_confused_k=5)
    assert cm.shape == (6, 6)
    assert int(cm.sum()) == 8
    assert metrics["accuracy"] == pytest.approx(5 / 8, abs=1e-6)
    assert metrics["group_metrics"]["digit"]["accuracy"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["group_metrics"]["uppercase"]["accuracy"] == pytest.approx(2 / 3, abs=1e-6)
    assert metrics["group_metrics"]["lowercase"]["accuracy"] == pytest.approx(1 / 2, abs=1e-6)
    assert metrics["group_metrics"]["digit"]["error_destinations"]["uppercase"] == 1
    assert metrics["group_metrics"]["uppercase"]["error_destinations"]["lowercase"] == 1
    assert metrics["error_breakdown"]["total_errors"] == 3
    assert metrics["error_breakdown"]["exact_case_pair_confusions"]["count"] == 2
    assert metrics["error_breakdown"]["ambiguous_digit_letter_confusions"]["count"] == 1
    assert "classification_report_text" in metrics
    assert len(metrics["per_class"]) == 6


def test_persistence_roundtrip_and_error_handling(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    pytest.importorskip("joblib")

    images, labels = _make_synthetic_dataset(num_classes=6, samples_per_class=10, seed=19)
    cfg = ClassicalExperimentConfig(
        run_id="persist_test",
        model_name="logreg_sgd",
        hyperparameters={"alpha": 1e-3, "average": True},
        val_fraction=0.2,
        seed=42,
        batch_size=12,
        epochs=2,
        num_classes=6,
    )
    res = train_classical_model(images, labels, config=cfg)
    prep = ImagePreprocessor()
    sample_x = prep.preprocess_batch(images[:8], flatten=True)

    artifact_dir = tmp_path / "artifact"
    meta = {
        "model_name": cfg.model_name,
        "preprocessing": prep.metadata(),
        "configuration": cfg.to_dict(),
    }
    model_path, meta_path = save_classical_artifact(
        res.pipeline,
        artifact_dir,
        metadata=meta,
        model_version="1.0.0",
        expected_features=784,
        num_classes=6,
    )
    assert model_path.is_file() and meta_path.is_file()

    # Refuse accidental overwrite.
    with pytest.raises(ArtifactError, match="Refusing to overwrite"):
        save_classical_artifact(
            res.pipeline,
            artifact_dir,
            metadata=meta,
            expected_features=784,
            num_classes=6,
            overwrite=False,
        )

    roundtrip = verify_artifact_roundtrip(
        res.pipeline,
        artifact_dir,
        sample_x,
        expected_features=784,
        expected_num_classes=6,
    )
    assert roundtrip["labels_identical"] is True
    assert roundtrip["checksum_verified"] is True

    # Dimension validation errors.
    with pytest.raises(ArtifactError, match="expected_features"):
        load_classical_artifact(artifact_dir, expected_features=100, expected_num_classes=6)
    with pytest.raises(ArtifactError, match="num_classes"):
        load_classical_artifact(artifact_dir, expected_features=784, expected_num_classes=62)
    with pytest.raises(ConfigurationError, match="784"):
        predict_from_features(res.pipeline, np.zeros((2, 10), dtype=np.float32))

    # Missing directory.
    with pytest.raises(ArtifactError, match="does not exist"):
        load_classical_artifact(tmp_path / "nonexistent")

    # Tampered model checksum.
    tampered_dir = tmp_path / "tampered"
    tampered_dir.mkdir()
    (tampered_dir / MODEL_FILENAME).write_bytes(b"corrupted bytes")
    (tampered_dir / METADATA_FILENAME).write_text(meta_path.read_text(encoding="utf-8"))
    with pytest.raises(ArtifactError, match="Checksum mismatch"):
        load_classical_artifact(tampered_dir, verify_checksum=True)

    # Corrupt metadata JSON.
    corrupt_meta_dir = tmp_path / "corrupt_meta"
    corrupt_meta_dir.mkdir()
    (corrupt_meta_dir / MODEL_FILENAME).write_bytes(model_path.read_bytes())
    (corrupt_meta_dir / METADATA_FILENAME).write_text("{not valid json", encoding="utf-8")
    with pytest.raises(ArtifactError, match="Corrupt artifact metadata"):
        load_classical_artifact(corrupt_meta_dir)

    # Unsupported schema version.
    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir()
    bad_meta = json.loads(meta_path.read_text(encoding="utf-8"))
    bad_meta["schema_version"] = "99.0.0"
    (bad_schema_dir / MODEL_FILENAME).write_bytes(model_path.read_bytes())
    (bad_schema_dir / METADATA_FILENAME).write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ArtifactError, match="schema_version"):
        load_classical_artifact(bad_schema_dir)

    # Uncompressed artifact supports mmap_mode='r' reload with exact prediction equivalence.
    mmap_dir = tmp_path / "mmap_artifact"
    save_classical_artifact(
        res.pipeline,
        mmap_dir,
        metadata=meta,
        model_version="1.0.0",
        expected_features=784,
        num_classes=6,
        compress=0,
    )
    mmap_roundtrip = verify_artifact_roundtrip(
        res.pipeline,
        mmap_dir,
        sample_x,
        expected_features=784,
        expected_num_classes=6,
        mmap_mode="r",
    )
    assert mmap_roundtrip["labels_identical"] is True
    assert mmap_roundtrip["checksum_verified"] is True


def test_visualization_helpers_write_valid_pngs(tmp_path: Path) -> None:
    pytest.importorskip("sklearn")
    records = _synthetic_class_records()
    images, labels = _make_synthetic_dataset(num_classes=6, samples_per_class=8, seed=31)
    cfg = ClassicalExperimentConfig(
        run_id="viz_test",
        model_name="logreg_sgd",
        val_fraction=0.25,
        seed=42,
        batch_size=12,
        epochs=1,
        num_classes=6,
    )
    res = train_classical_model(images, labels, config=cfg)
    metrics, cm, _, _ = evaluate_model(res.pipeline, images, labels, records, split_name="val")
    summary_rows = [
        {
            "run_id": "viz_test",
            "train_samples_fitted": res.train_samples_fitted,
            "train_duration_seconds": res.train_duration_seconds,
            "val_accuracy": metrics["accuracy"],
            "val_macro_f1": metrics["macro_f1"],
            "val_weighted_f1": metrics["weighted_f1"],
            "digit_accuracy": metrics["group_metrics"]["digit"]["accuracy"],
            "uppercase_accuracy": metrics["group_metrics"]["uppercase"]["accuracy"],
            "lowercase_accuracy": metrics["group_metrics"]["lowercase"]["accuracy"],
            "selected_best": True,
        }
    ]
    p1 = render_model_comparison_chart(summary_rows, tmp_path / "cmp.png")
    p2 = render_confusion_matrix_heatmap(cm, records, "Test CM", tmp_path / "cm.png")
    p3 = render_group_and_error_chart(summary_rows, metrics, "viz_test", tmp_path / "grp.png")
    p4 = render_weakest_and_confused_chart(metrics, "viz_test", tmp_path / "err.png")
    for path in (p1, p2, p3, p4):
        assert path.is_file() and path.stat().st_size > 1000
        with Image.open(path) as img:
            assert img.width > 500 and img.height > 200
