"""Consistent batched and single-image prediction helpers for classical ML models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from inkvision.exceptions import ArtifactError, ConfigurationError
from inkvision.models.classical.models import (
    get_pipeline_expected_features,
    validate_feature_matrix,
)
from inkvision.preprocessing.config import FLATTENED_FEATURES
from inkvision.preprocessing.pipeline import ImagePreprocessor


def _validate_pipeline_features(pipeline: Any, x: np.ndarray, expected_features: int) -> None:
    validate_feature_matrix(x, expected_features=expected_features)
    model_features = get_pipeline_expected_features(pipeline)
    if model_features is not None and model_features != x.shape[1]:
        raise ArtifactError(
            f"Model expects {model_features} input features, received {x.shape[1]}."
        )


def predict_from_features(
    pipeline: Any,
    features: np.ndarray,
    *,
    expected_features: int = FLATTENED_FEATURES,
) -> np.ndarray:
    """Predict integer class indices from a validated ``(N, F)`` feature matrix."""
    x = validate_feature_matrix(features, expected_features=expected_features)
    _validate_pipeline_features(pipeline, x, expected_features)
    preds = np.asarray(pipeline.predict(x), dtype=np.int64)
    if preds.ndim != 1 or preds.shape[0] != x.shape[0]:
        raise ArtifactError(
            f"Unexpected prediction shape {preds.shape} for input batch of {x.shape[0]} samples."
        )
    return preds


def predict_batches(
    pipeline: Any,
    images: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    preprocessor: ImagePreprocessor | None = None,
    apply_orientation: bool = False,
    batch_size: int = 4096,
    expected_features: int = FLATTENED_FEATURES,
) -> np.ndarray:
    """Run memory-bounded batched predictions over ``(N, 28, 28)`` images."""
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ConfigurationError(f"batch_size must be a positive integer, got {batch_size!r}.")
    prep = preprocessor or ImagePreprocessor()
    order = np.arange(images.shape[0], dtype=np.int64) if indices is None else np.asarray(indices)
    if order.ndim != 1 or order.size == 0:
        raise ConfigurationError("indices must be a non-empty 1D array.")

    preds = np.empty(order.shape[0], dtype=np.int64)
    cursor = 0
    for start in range(0, order.shape[0], batch_size):
        batch_idx = order[start : start + batch_size]
        raw_batch = np.asarray(images[batch_idx])
        flat_x = prep.preprocess_batch(
            raw_batch,
            apply_orientation=apply_orientation,
            flatten=True,
        )
        batch_preds = predict_from_features(
            pipeline,
            flat_x,
            expected_features=expected_features,
        )
        batch_len = int(batch_preds.shape[0])
        preds[cursor : cursor + batch_len] = batch_preds
        cursor += batch_len
    return preds


def predict_single_image(
    pipeline: Any,
    source: Path | str | Image.Image | np.ndarray,
    *,
    already_canonical: bool = False,
    preprocessor: ImagePreprocessor | None = None,
    class_records: list[dict[str, object]] | None = None,
    top_k: int = 5,
    expected_features: int = FLATTENED_FEATURES,
) -> dict[str, object]:
    """Preprocess one image via ``ImagePreprocessor`` and return prediction + optional Top-K."""
    if top_k <= 0:
        raise ConfigurationError("top_k must be a positive integer.")
    prep = preprocessor or ImagePreprocessor()
    nchw = prep.preprocess_for_inference(source, already_canonical=already_canonical)
    flat_x = prep.flatten_batch(nchw)
    pred_idx = int(predict_from_features(pipeline, flat_x, expected_features=expected_features)[0])

    char_lookup = (
        {int(r["class_index"]): str(r["character"]) for r in class_records}
        if class_records is not None
        else {}
    )
    group_lookup = (
        {int(r["class_index"]): str(r["group"]) for r in class_records}
        if class_records is not None
        else {}
    )

    result: dict[str, object] = {
        "predicted_class": pred_idx,
        "predicted_character": char_lookup.get(pred_idx),
        "predicted_group": group_lookup.get(pred_idx),
        "score_type": None,
        "top_k": [],
    }

    classes = np.asarray(getattr(pipeline, "classes_", []))
    scores: np.ndarray | None = None
    score_type: str | None = None
    if hasattr(pipeline, "predict_proba"):
        try:
            probs = np.asarray(pipeline.predict_proba(flat_x))
            if probs.ndim == 2 and probs.shape[0] == 1 and probs.shape[1] == classes.size:
                scores = probs[0]
                score_type = "probability"
        except Exception:
            scores = None
    if scores is None and hasattr(pipeline, "decision_function"):
        try:
            dec = np.asarray(pipeline.decision_function(flat_x))
            if dec.ndim == 2 and dec.shape[0] == 1 and dec.shape[1] == classes.size:
                scores = dec[0]
                score_type = "decision_function"
        except Exception:
            scores = None

    if scores is not None and classes.size > 0:
        k = min(top_k, int(classes.size))
        order = np.argsort(-scores)[:k]
        result["score_type"] = score_type
        result["top_k"] = [
            {
                "class_index": int(classes[i]),
                "character": char_lookup.get(int(classes[i])),
                "group": group_lookup.get(int(classes[i])),
                "score": float(scores[i]),
            }
            for i in order
        ]
    return result
