"""Official EMNIST orientation transformation utilities.

EMNIST binary IDX images derived from NIST Special Database 19 are stored in
transposed (row/column swapped) order relative to upright human reading
orientation, as documented by Cohen et al. (2017) and torchvision's EMNIST
loader notes. Transposing the final two axes (``np.swapaxes(..., -2, -1)``)
restores upright reading orientation (equivalently rotating 90 degrees
clockwise and flipping horizontally).
"""

from __future__ import annotations

import numpy as np

from inkvision.exceptions import DatasetValidationError

EMNIST_ORIENTATION_TRANSFORM = "transpose"


def orient_emnist_image(image: np.ndarray) -> np.ndarray:
    """Convert raw EMNIST image(s) from IDX storage order to upright orientation.

    Supports either a single 2D image ``(H, W)`` or a batch 3D array ``(N, H, W)``.
    Returns a contiguous copy so downstream consumers do not accidentally mutate
    read-only memory buffers.
    """
    if image.ndim not in (2, 3):
        raise DatasetValidationError(
            f"Expected a 2D (H, W) or 3D (N, H, W) image array, got shape {image.shape}."
        )
    return np.ascontiguousarray(np.swapaxes(image, -2, -1))


def describe_orientation_transform() -> dict[str, str]:
    """Return structured metadata describing the verified EMNIST orientation transform."""
    return {
        "transform": EMNIST_ORIENTATION_TRANSFORM,
        "numpy_operation": "np.swapaxes(image, -2, -1)",
        "equivalent_image_operation": "rotate 90° clockwise then flip horizontally",
        "rationale": (
            "EMNIST IDX images are stored transposed relative to upright reading orientation "
            "(Cohen et al., 2017)."
        ),
    }
