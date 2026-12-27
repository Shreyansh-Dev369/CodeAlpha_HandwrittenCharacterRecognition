"""Decoupled final inference interface for InkVision (no training-code dependencies)."""

from inkvision.inference.predictor import (
    CALIBRATION_FILENAME,
    DEFAULT_MODEL_RELATIVE_DIR,
    InkVisionPredictor,
    clear_predictor_cache,
    get_default_predictor,
)
from inkvision.inference.schemas import (
    PredictionCandidate,
    PredictionResult,
    format_readable_character_name,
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
