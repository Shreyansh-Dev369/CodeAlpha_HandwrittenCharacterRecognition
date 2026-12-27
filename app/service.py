"""Prediction service layer wrapping the decoupled InkVisionPredictor interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from app.config import (
    DEFAULT_TOP_K,
    LOW_CONFIDENCE_THRESHOLD,
    format_bytes,
    resolve_model_dir,
)
from app.errors import ModelUnavailableError, format_user_error
from app.image_io import AnalysisViews, ValidatedInputImage, prepare_analysis_views
from inkvision.exceptions import ArtifactError, InkVisionError
from inkvision.inference.schemas import PredictionResult

if TYPE_CHECKING:
    from inkvision.inference.predictor import InkVisionPredictor

# Verified EMNIST ByClass lookalike clusters from Phase 6 evaluation.
LOOKALIKE_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("0", "O", "o"),
    ("1", "I", "l"),
    ("5", "S", "s"),
    ("2", "Z", "z"),
)

_CHAR_TO_CLUSTER: dict[str, tuple[str, ...]] = {
    ch: cluster for cluster in LOOKALIKE_CLUSTERS for ch in cluster
}


@dataclass(frozen=True)
class ModelStatus:
    """Readiness snapshot displayed in the header and model-information views."""

    ready: bool
    model_dir: str
    model_name: str
    model_version: str
    run_id: str | None
    preprocessing_version: str | None
    calibrated: bool
    temperature: float | None
    num_classes: int | None
    total_params: int | None
    size_label: str
    checksum_short: str | None
    device: str
    error_message: str | None = None


@dataclass(frozen=True)
class TopKDisplayRow:
    """Render-ready ranked candidate row."""

    rank: int
    rank_tag: str
    class_index: int
    character: str
    readable_name: str
    group: str
    confidence: float
    pct_label: str
    bar_width_pct: float
    is_top1: bool
    calibrated: bool


@dataclass(frozen=True)
class AmbiguityNotice:
    """Structured diagnostic notice for blank, low-confidence, or lookalike results."""

    level: str  # "warning" or "info"
    title: str
    detail: str


@dataclass(frozen=True)
class RecognitionResponse:
    """Complete bundle returned by the recognition service to the UI layer."""

    result: PredictionResult
    top_k_rows: tuple[TopKDisplayRow, ...]
    analysis: AnalysisViews
    input_meta: dict[str, Any]
    ambiguity_notice: AmbiguityNotice | None
    confidence_note: str


def build_top_k_display_data(result: PredictionResult) -> tuple[TopKDisplayRow, ...]:
    """Convert typed ``PredictionResult`` candidates into display-ready ranked rows."""
    rows: list[TopKDisplayRow] = []
    for candidate in result.top_k:
        clamped = min(max(float(candidate.confidence), 0.0), 1.0)
        rows.append(
            TopKDisplayRow(
                rank=candidate.rank,
                rank_tag=f"TOP-{candidate.rank:02d}",
                class_index=candidate.class_index,
                character=candidate.character,
                readable_name=candidate.readable_name,
                group=candidate.group,
                confidence=clamped,
                pct_label=f"{clamped * 100:.1f}%",
                bar_width_pct=round(clamped * 100.0, 2),
                is_top1=candidate.rank == 1,
                calibrated=candidate.calibrated,
            )
        )
    return tuple(rows)


def detect_ambiguity_notice(
    result: PredictionResult,
    *,
    low_confidence_threshold: float = LOW_CONFIDENCE_THRESHOLD,
) -> AmbiguityNotice | None:
    """Surface honest warnings when inputs are blank, uncertain, or visually confusable."""
    if result.is_blank_input:
        return AmbiguityNotice(
            level="warning",
            title="No ink detected",
            detail=(
                "The preprocessed 28x28 frame is empty. Draw a darker, centered character "
                "or upload an image with clear foreground contrast."
            ),
        )

    if len(result.top_k) >= 2:
        first, second = result.top_k[0], result.top_k[1]
        if (
            first.character.lower() == second.character.lower()
            and first.character != second.character
        ):
            return AmbiguityNotice(
                level="info",
                title=f"Case ambiguity: {first.character} vs. {second.character}",
                detail=(
                    f"Isolated glyphs are scaled to fill the same 28x28 box without line-height "
                    f"context, so uppercase '{first.character.upper()}' and lowercase "
                    f"'{first.character.lower()}' often compete closely."
                ),
            )
        cluster = _CHAR_TO_CLUSTER.get(first.character)
        if cluster is not None and second.character in cluster:
            cluster_label = " / ".join(cluster)
            return AmbiguityNotice(
                level="info",
                title=f"Lookalike group detected ({cluster_label})",
                detail=(
                    f"Top candidates include {first.readable_name} ({first.confidence * 100:.1f}%) "
                    f"and {second.readable_name} ({second.confidence * 100:.1f}%). "
                    "Without surrounding word context, these glyphs are commonly confused."
                ),
            )

    if result.confidence < low_confidence_threshold:
        return AmbiguityNotice(
            level="warning",
            title="Low model confidence",
            detail=(
                f"Top-1 probability is {result.confidence * 100:.1f}%. "
                "Inspect the top-5 ranking and the 28x28 preview; redrawing or cropping "
                "tighter around a single character may improve clarity."
            ),
        )

    cluster_top1 = _CHAR_TO_CLUSTER.get(result.predicted_character)
    if cluster_top1 is not None:
        cluster_label = " / ".join(cluster_top1)
        return AmbiguityNotice(
            level="info",
            title=f"Visually confusable class ({cluster_label})",
            detail=(
                f"{result.predicted_readable_name.capitalize()} belongs to a known ambiguous "
                f"glyph family in EMNIST ByClass. Verify against the runner-up candidates."
            ),
        )

    return None


def build_model_status(
    predictor: InkVisionPredictor | None,
    *,
    model_dir: Path,
    error_message: str | None = None,
) -> ModelStatus:
    """Summarize loaded predictor state cleanly for header and model-info panels."""
    if predictor is None:
        return ModelStatus(
            ready=False,
            model_dir=str(model_dir),
            model_name="InkVisionCNN",
            model_version="unavailable",
            run_id=None,
            preprocessing_version=None,
            calibrated=False,
            temperature=None,
            num_classes=None,
            total_params=None,
            size_label="Unavailable",
            checksum_short=None,
            device="cpu",
            error_message=error_message or "Model artifact not found at the configured location.",
        )

    info = predictor.get_model_info()
    sha = info.get("checkpoint_sha256")
    size_bytes = info.get("checkpoint_size_bytes")
    return ModelStatus(
        ready=True,
        model_dir=str(info.get("artifact_dir", model_dir)),
        model_name=str(info.get("model_name", predictor.model_name)),
        model_version=str(info.get("model_version", predictor.model_version)),
        run_id=None
        if info.get("selected_from_run_id") is None
        else str(info["selected_from_run_id"]),
        preprocessing_version=str(info.get("preprocessing_version", "1.0.0")),
        calibrated=bool(info.get("calibrated", False)),
        temperature=float(info.get("temperature", 1.0)),
        num_classes=int(info.get("num_classes", 62)),
        total_params=int(info.get("total_params", 0)),
        size_label=format_bytes(None if size_bytes is None else int(size_bytes)),
        checksum_short=None if not sha else f"{str(sha)[:12]}",
        device=str(info.get("device", "cpu")),
        error_message=None,
    )


def load_predictor_safely(
    model_dir: Path | str | None = None,
    *,
    num_threads: int = 4,
) -> tuple[InkVisionPredictor | None, ModelStatus]:
    """Load the cached default predictor and return a safe status snapshot."""
    from inkvision.inference import get_default_predictor

    target_dir = resolve_model_dir(model_dir)
    try:
        predictor = get_default_predictor(
            target_dir,
            device="cpu",
            num_threads=num_threads,
            use_channels_last=True,
        )
        return predictor, build_model_status(predictor, model_dir=target_dir)
    except (ArtifactError, InkVisionError, OSError, RuntimeError) as exc:
        return None, build_model_status(
            None,
            model_dir=target_dir,
            error_message=format_user_error(exc),
        )


def run_recognition(
    predictor: InkVisionPredictor | None,
    validated_input: ValidatedInputImage,
    *,
    top_k: int = DEFAULT_TOP_K,
) -> RecognitionResponse:
    """Preprocess once via the shared pipeline and invoke ``InkVisionPredictor``."""
    if predictor is None:
        raise ModelUnavailableError(
            "Model artifacts are not currently available. Check Model Information or "
            "deployment configuration for setup instructions."
        )

    analysis = prepare_analysis_views(validated_input.image, predictor.preprocessor)
    # adapted_28_uint8 came straight from the shared preprocessing helpers, so
    # already_canonical=True skips redundant resizing while remaining bit-identical.
    result = predictor.predict(analysis.adapted_28_uint8, already_canonical=True, top_k=top_k)
    top_k_rows = build_top_k_display_data(result)
    ambiguity_notice = detect_ambiguity_notice(result)

    if result.calibrated:
        confidence_note = (
            f"Temperature-calibrated probability (T={result.temperature:.3f}, fitted on "
            "validation split). Higher confidence indicates stronger similarity to EMNIST "
            "training glyphs, not a guarantee of correctness."
        )
    else:
        confidence_note = (
            "Uncalibrated softmax score. Confidence is not a guarantee of correctness."
        )

    return RecognitionResponse(
        result=result,
        top_k_rows=top_k_rows,
        analysis=analysis,
        input_meta=validated_input.metadata_dict(),
        ambiguity_notice=ambiguity_notice,
        confidence_note=confidence_note,
    )
