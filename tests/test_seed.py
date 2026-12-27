"""Tests for reproducible random seed helpers."""

import os
import random

import pytest

from inkvision.exceptions import ConfigurationError
from inkvision.utils.seed import set_global_seed


def test_set_global_seed_reproduces_python_random() -> None:
    status_a = set_global_seed(1234, seed_torch=False)
    sample_a = [random.random() for _ in range(5)]

    status_b = set_global_seed(1234, seed_torch=False)
    sample_b = [random.random() for _ in range(5)]

    assert status_a.python_random is True
    assert status_a.torch_random is False
    assert status_a == status_b
    assert sample_a == sample_b
    assert os.environ["PYTHONHASHSEED"] == "1234"


def test_set_global_seed_reproduces_numpy_when_installed() -> None:
    np = pytest.importorskip("numpy")

    status = set_global_seed(2026, seed_torch=False)
    first = np.random.rand(5)

    set_global_seed(2026, seed_torch=False)
    second = np.random.rand(5)

    assert status.numpy_random is True
    assert np.array_equal(first, second)


@pytest.mark.parametrize("bad_seed", [-1, 2**32, True, "42", 3.14])
def test_set_global_seed_rejects_invalid_values(bad_seed: object) -> None:
    with pytest.raises(ConfigurationError):
        set_global_seed(bad_seed, seed_torch=False)  # type: ignore[arg-type]
