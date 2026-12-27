"""Tests for centralized configuration defaults and validation."""

import pytest

from inkvision.config import (
    DATASET_NAME,
    DATASET_SPLIT,
    DEFAULT_SEED,
    IMAGE_CHANNELS,
    IMAGE_SIZE,
    NUM_CLASSES,
    NUM_DIGITS,
    NUM_LOWERCASE,
    NUM_UPPERCASE,
    DatasetConfig,
    ProjectConfig,
    TrainingConfig,
)
from inkvision.exceptions import ConfigurationError


def test_dataset_constants_and_defaults() -> None:
    assert DATASET_NAME == "emnist"
    assert DATASET_SPLIT == "byclass"
    assert NUM_DIGITS == 10
    assert NUM_UPPERCASE == 26
    assert NUM_LOWERCASE == 26
    assert NUM_CLASSES == 62
    assert IMAGE_SIZE == (28, 28)
    assert IMAGE_CHANNELS == 1

    cfg = DatasetConfig()
    assert cfg.preserve_official_splits is True
    assert cfg.num_classes == NUM_CLASSES


def test_project_config_defaults() -> None:
    cfg = ProjectConfig.default()
    assert cfg.project_name == "InkVision"
    assert cfg.dataset == DatasetConfig()
    assert cfg.training.seed == DEFAULT_SEED
    assert cfg.log_level == "INFO"
    assert (cfg.paths.root / "pyproject.toml").is_file()


def test_log_level_normalization() -> None:
    cfg = ProjectConfig.default()
    debug_cfg = ProjectConfig(paths=cfg.paths, log_level=" debug ")
    assert debug_cfg.log_level == "DEBUG"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_classes": 0},
        {"num_classes": True},
        {"name": "   "},
        {"split": ""},
        {"image_size": (28,)},
        {"image_size": (28, 0)},
        {"channels": -1},
    ],
)
def test_dataset_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        DatasetConfig(**kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"seed": -1},
        {"seed": True},
        {"batch_size": 0},
        {"epochs": 0},
        {"learning_rate": 0.0},
        {"learning_rate": float("nan")},
        {"learning_rate": float("inf")},
        {"weight_decay": -0.1},
        {"weight_decay": float("nan")},
        {"val_fraction": 0.0},
        {"val_fraction": 0.5},
        {"val_fraction": float("nan")},
    ],
)
def test_training_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ConfigurationError):
        TrainingConfig(**kwargs)  # type: ignore[arg-type]


def test_project_config_rejects_invalid_log_level() -> None:
    with pytest.raises(ConfigurationError):
        ProjectConfig(log_level="NOT_A_LEVEL")
