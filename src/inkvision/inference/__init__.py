"""Decoupled final inference interface for InkVision (no training-code dependencies)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from inkvision.inference.schemas import (
    CALIBRATION_FILENAME,
    DEFAULT_MODEL_RELATIVE_DIR,
    PredictionCandidate,
    PredictionResult,
    format_readable_character_name,
)

if TYPE_CHECKING:
    from inkvision.inference.predictor import (
        InkVisionPredictor,
        clear_predictor_cache,
        get_default_predictor,
    )

__all__ = [
    "CALIBRATION_FILENAME",
    "DEFAULT_MODEL_RELATIVE_DIR",
    "InkVisionPredictor",
    "PredictionCandidate",
    "PredictionResult",
    "clear_predictor_cache",
    "format_readable_character_name",
    "get_default_predictor",
]

_LAZY_PREDICTOR_EXPORTS = {
    "InkVisionPredictor",
    "clear_predictor_cache",
    "get_default_predictor",
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_PREDICTOR_EXPORTS:
        from inkvision.inference import predictor

        return getattr(predictor, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
