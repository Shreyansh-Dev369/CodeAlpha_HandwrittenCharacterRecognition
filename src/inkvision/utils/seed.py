"""Reproducible random seed utilities across Python and optional ML libraries."""

from __future__ import annotations

import os
import random
from dataclasses import dataclass

from inkvision.exceptions import ConfigurationError

_MAX_SEED = 2**32 - 1


@dataclass(frozen=True)
class SeedStatus:
    """Summary of which random number generators were seeded."""

    seed: int
    python_random: bool
    numpy_random: bool
    torch_random: bool
    deterministic: bool


def _validate_seed(seed: int) -> int:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ConfigurationError(f"Seed must be an integer, got {type(seed).__name__}.")
    if not (0 <= seed <= _MAX_SEED):
        raise ConfigurationError(f"Seed must be in [0, {_MAX_SEED}], got {seed}.")
    return seed


def set_global_seed(
    seed: int = 42,
    *,
    deterministic: bool = False,
    seed_torch: bool = True,
) -> SeedStatus:
    """Seed Python, NumPy (when installed), and optionally PyTorch (when installed).

    Note:
        Setting ``PYTHONHASHSEED`` here records the value for child processes, but
        full hash-seed determinism in Python requires setting ``PYTHONHASHSEED``
        before interpreter startup.

    Args:
        seed: Non-negative 32-bit integer seed.
        deterministic: When True and PyTorch is seeded, enable deterministic
            algorithms and disable cuDNN benchmarking.
        seed_torch: Set to False to skip importing/seeding PyTorch in lightweight
            scripts or tests.

    Returns:
        ``SeedStatus`` describing which generators were seeded.
    """
    validated = _validate_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(validated)
    random.seed(validated)

    numpy_seeded = False
    try:
        import numpy as np
    except ImportError:
        pass
    else:
        np.random.seed(validated)
        numpy_seeded = True

    torch_seeded = False
    if seed_torch:
        try:
            import torch
        except ImportError:
            pass
        else:
            torch.manual_seed(validated)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(validated)
            if deterministic:
                if hasattr(torch.backends, "cudnn"):
                    torch.backends.cudnn.deterministic = True
                    torch.backends.cudnn.benchmark = False
                torch.use_deterministic_algorithms(True, warn_only=True)
            torch_seeded = True

    return SeedStatus(
        seed=validated,
        python_random=True,
        numpy_random=numpy_seeded,
        torch_random=torch_seeded,
        deterministic=deterministic,
    )
