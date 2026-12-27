"""Stable output schemas for InkVision single-image and batch inference."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_MODEL_RELATIVE_DIR = Path("artifacts/models/cnn/best")
CALIBRATION_FILENAME = "calibration.json"


def format_readable_character_name(character: str, group: str) -> str:
    """Return an unambiguous human-readable label (e.g., ``digit '0'``, ``uppercase 'O'``)."""
    label_group = group.strip().lower() if group else "character"
    return f"{label_group} '{character}'"


@dataclass(frozen=True)
class PredictionCandidate:
    """One ranked candidate class returned by ``InkVisionPredictor``."""

    rank: int
    class_index: int
    character: str
    readable_name: str
    group: str
    confidence: float
    calibrated: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "rank": self.rank,
            "class_index": self.class_index,
            "character": self.character,
            "readable_name": self.readable_name,
            "group": self.group,
            "confidence": round(self.confidence, 6),
            "calibrated": self.calibrated,
        }


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction result for one handwritten character image."""

    predicted_class: int
    predicted_character: str
    predicted_readable_name: str
    predicted_group: str
    confidence: float
    calibrated: bool
    temperature: float
    top_k: tuple[PredictionCandidate, ...]
    latency_ms: float
    is_blank_input: bool
    model_name: str
    model_version: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "predicted_class": self.predicted_class,
            "predicted_character": self.predicted_character,
            "predicted_readable_name": self.predicted_readable_name,
            "predicted_group": self.predicted_group,
            "confidence": round(self.confidence, 6),
            "calibrated": self.calibrated,
            "temperature": self.temperature,
            "top_k": [c.to_dict() for c in self.top_k],
            "latency_ms": round(self.latency_ms, 4),
            "is_blank_input": self.is_blank_input,
            "model_name": self.model_name,
            "model_version": self.model_version,
        }
