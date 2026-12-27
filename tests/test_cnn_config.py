"""Unit tests for CNN configuration validation and train-only class weighting."""

from __future__ import annotations

import numpy as np
import pytest

from inkvision.exceptions import ConfigurationError
from inkvision.models.cnn.config import (
    CNNArchitectureConfig,
    CNNTrainingConfig,
    compute_train_class_weights,
)


def test_architecture_config_roundtrip_and_validation() -> None:
    cfg = CNNArchitectureConfig(channels=(24, 48, 96), head_dim=192)
    assert CNNArchitectureConfig.from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ConfigurationError, match="num_classes"):
        CNNArchitectureConfig(num_classes=1)
    with pytest.raises(ConfigurationError, match="channels"):
        CNNArchitectureConfig(channels=(16, 32))  # type: ignore[arg-type]
    with pytest.raises(ConfigurationError, match="dropout_head"):
        CNNArchitectureConfig(dropout_head=1.0)


def test_training_config_enforces_test_isolation_and_bounds() -> None:
    cfg = CNNTrainingConfig(run_id="cnn_test", epochs=5, batch_size=64)
    assert cfg.to_dict()["test_partition_used"] is False

    with pytest.raises(ConfigurationError, match="evaluation_split"):
        CNNTrainingConfig(run_id="bad", evaluation_split="test")
    with pytest.raises(ConfigurationError, match="optimizer"):
        CNNTrainingConfig(run_id="bad", optimizer="rmsprop")
    with pytest.raises(ConfigurationError, match="scheduler"):
        CNNTrainingConfig(run_id="bad", scheduler="onecycle")
    with pytest.raises(ConfigurationError, match="device"):
        CNNTrainingConfig(run_id="bad", device="tpu")
    with pytest.raises(ConfigurationError, match="class_weight_power"):
        CNNTrainingConfig(run_id="bad", class_weight_power=1.5)


def test_compute_train_class_weights() -> None:
    labels = np.array([0] * 100 + [1] * 10 + [2] * 10, dtype=np.int64)
    assert compute_train_class_weights(labels, num_classes=3, power=0.0) is None

    weights = compute_train_class_weights(labels, num_classes=3, power=0.5)
    assert weights is not None
    assert weights.shape == (3,)
    assert weights.dtype == np.float32
    assert float(weights.mean()) == pytest.approx(1.0, abs=1e-5)
    assert float(weights[1]) > float(weights[0])
    assert float(weights[1]) == pytest.approx(float(weights[2]), abs=1e-6)
