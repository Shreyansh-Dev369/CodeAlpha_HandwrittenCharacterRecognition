"""Unit tests for classical ML configuration, split isolation, and validation helpers."""

from __future__ import annotations

import numpy as np
import pytest

from inkvision.exceptions import ConfigurationError, DatasetNotReadyError
from inkvision.models.classical.config import (
    ClassicalExperimentConfig,
    assert_train_val_isolation,
    create_stratified_subset,
    hash_indices,
    is_streaming_model,
)
from inkvision.models.classical.evaluation import load_class_mapping_records
from inkvision.models.classical.models import validate_feature_matrix, validate_label_array
from inkvision.models.classical.tracking import load_dataset_manifest_summary


def test_config_rejects_test_split_and_invalid_values() -> None:
    cfg = ClassicalExperimentConfig(run_id="ok_run", model_name="logreg_sgd")
    assert cfg.to_dict()["test_partition_used"] is False
    assert is_streaming_model("logreg_sgd") is True
    assert is_streaming_model("linear_svm_sgd") is True
    assert is_streaming_model("random_forest") is False

    with pytest.raises(ConfigurationError, match="evaluation_split"):
        ClassicalExperimentConfig(
            run_id="bad_split",
            model_name="logreg_sgd",
            evaluation_split="test",
        )
    with pytest.raises(ConfigurationError, match="Unsupported model_name"):
        ClassicalExperimentConfig(run_id="bad_model", model_name="xgboost")
    with pytest.raises(ConfigurationError, match="Unsupported scaler"):
        ClassicalExperimentConfig(run_id="bad_scaler", model_name="logreg_sgd", scaler="minmax")
    with pytest.raises(ConfigurationError, match="finite"):
        ClassicalExperimentConfig(
            run_id="nan_hp",
            model_name="logreg_sgd",
            hyperparameters={"alpha": float("nan")},
        )
    with pytest.raises(ConfigurationError, match="run_id"):
        ClassicalExperimentConfig(run_id="   ", model_name="dummy_majority")


def test_train_val_isolation_guards() -> None:
    assert_train_val_isolation(np.array([0, 2, 4]), np.array([1, 3]), n_train_total=5)

    with pytest.raises(ConfigurationError, match="leakage"):
        assert_train_val_isolation(np.array([0, 1, 2]), np.array([2, 3]), n_train_total=5)
    with pytest.raises(ConfigurationError, match="duplicate"):
        assert_train_val_isolation(np.array([0, 0, 1]), np.array([2, 3]), n_train_total=5)
    with pytest.raises(ConfigurationError, match="out of bounds"):
        assert_train_val_isolation(np.array([0, 1]), np.array([5]), n_train_total=5)
    with pytest.raises(ConfigurationError, match="non-empty"):
        assert_train_val_isolation(np.array([], dtype=np.int64), np.array([0]), n_train_total=5)


def test_stratified_subset_deterministic_and_covers_all_classes() -> None:
    labels = np.array([0] * 30 + [1] * 10 + [2] * 2, dtype=np.int64)
    pool = np.arange(labels.size, dtype=np.int64)
    sub_a = create_stratified_subset(pool, labels, max_samples=12, seed=7)
    sub_b = create_stratified_subset(pool, labels, max_samples=12, seed=7)

    assert np.array_equal(sub_a, sub_b)
    assert hash_indices(sub_a) == hash_indices(sub_b)
    assert sub_a.size == 12
    assert set(np.unique(labels[sub_a]).tolist()) == {0, 1, 2}

    with pytest.raises(ConfigurationError, match="smaller than class count"):
        create_stratified_subset(pool, labels, max_samples=2, seed=7)


def test_feature_and_label_validators() -> None:
    x = np.zeros((4, 784), dtype=np.float32)
    assert validate_feature_matrix(x).shape == (4, 784)

    with pytest.raises(ConfigurationError, match="2D"):
        validate_feature_matrix(np.zeros((4, 28, 28), dtype=np.float32))
    with pytest.raises(ConfigurationError, match="784"):
        validate_feature_matrix(np.zeros((4, 100), dtype=np.float32))
    with pytest.raises(ConfigurationError, match="NaN"):
        bad = x.copy()
        bad[0, 0] = np.nan
        validate_feature_matrix(bad)
    with pytest.raises(ConfigurationError, match="at least one"):
        validate_feature_matrix(np.zeros((0, 784), dtype=np.float32))

    y = np.array([0, 1, 2, 3], dtype=np.int64)
    assert validate_label_array(y, expected_length=4, num_classes=4).tolist() == [0, 1, 2, 3]
    with pytest.raises(ConfigurationError, match="range"):
        validate_label_array(np.array([0, 4], dtype=np.int64), num_classes=4)
    with pytest.raises(ConfigurationError, match="range"):
        validate_label_array(np.array([-1, 0], dtype=np.int64), num_classes=4)
    with pytest.raises(ConfigurationError, match="integers"):
        validate_label_array(np.array([0.0, 1.0], dtype=np.float32), num_classes=4)
    with pytest.raises(ConfigurationError, match="integers"):
        validate_label_array(np.array([True, False]), num_classes=4)
    with pytest.raises(ConfigurationError, match="does not match"):
        validate_label_array(np.array([0, 1], dtype=np.int64), expected_length=3, num_classes=4)


def test_missing_metadata_files_raise_clear_errors(tmp_path) -> None:
    with pytest.raises(DatasetNotReadyError):
        load_class_mapping_records(tmp_path / "missing_mapping.json")
    with pytest.raises(DatasetNotReadyError):
        load_dataset_manifest_summary(tmp_path / "missing_manifest.json")
