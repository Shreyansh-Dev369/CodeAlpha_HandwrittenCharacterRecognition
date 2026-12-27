"""Model registry, scikit-learn Pipeline builders, and feature validation."""

from __future__ import annotations

from typing import Any

import numpy as np

from inkvision.exceptions import ConfigurationError
from inkvision.models.classical.config import ClassicalExperimentConfig
from inkvision.preprocessing.config import FLATTENED_FEATURES


def validate_feature_matrix(
    features: np.ndarray,
    *,
    expected_features: int = FLATTENED_FEATURES,
) -> np.ndarray:
    """Validate that classical ML input is a non-empty, finite 2D matrix of expected width."""
    arr = np.asarray(features)
    if arr.ndim != 2:
        raise ConfigurationError(f"Expected 2D feature matrix (N, F), got shape {arr.shape}.")
    if arr.shape[0] == 0:
        raise ConfigurationError("Feature matrix must contain at least one sample.")
    if arr.shape[1] != expected_features:
        raise ConfigurationError(
            f"Expected {expected_features} flattened features, got {arr.shape[1]}."
        )
    if not np.issubdtype(arr.dtype, np.number):
        raise ConfigurationError(f"Feature matrix must be numeric, got dtype {arr.dtype}.")
    if not np.isfinite(arr).all():
        raise ConfigurationError("Feature matrix contains NaN or infinite values.")
    return arr


def validate_label_array(
    labels: np.ndarray,
    *,
    expected_length: int | None = None,
    num_classes: int | None = None,
) -> np.ndarray:
    """Validate that class labels are 1D integer values within ``[0, num_classes)``."""
    arr = np.asarray(labels)
    if arr.ndim != 1:
        raise ConfigurationError(f"Expected 1D label array, got shape {arr.shape}.")
    if arr.size == 0:
        raise ConfigurationError("Label array must not be empty.")
    if arr.dtype == np.bool_ or not np.issubdtype(arr.dtype, np.integer):
        raise ConfigurationError(f"Label array must contain integers, got dtype {arr.dtype}.")
    if expected_length is not None and arr.shape[0] != expected_length:
        raise ConfigurationError(
            f"Label count ({arr.shape[0]}) does not match sample count ({expected_length})."
        )
    if num_classes is not None:
        min_lbl = int(arr.min())
        max_lbl = int(arr.max())
        if min_lbl < 0 or max_lbl >= num_classes:
            raise ConfigurationError(
                f"Labels must be in [0, {num_classes - 1}], got range [{min_lbl}, {max_lbl}]."
            )
    return arr.astype(np.int64, copy=False)


def _build_estimator(model_name: str, params: dict[str, Any], seed: int) -> Any:
    """Construct a scikit-learn estimator for the requested classical model name."""
    from sklearn.dummy import DummyClassifier
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.linear_model import LogisticRegression, SGDClassifier
    from sklearn.svm import LinearSVC

    kwargs = dict(params)
    if model_name == "dummy_majority":
        kwargs.setdefault("strategy", "most_frequent")
        return DummyClassifier(**kwargs)

    if model_name == "logreg_sgd":
        kwargs.setdefault("loss", "log_loss")
        kwargs.setdefault("penalty", "l2")
        kwargs.setdefault("alpha", 1e-4)
        kwargs.setdefault("learning_rate", "optimal")
        kwargs.setdefault("average", True)
        kwargs.setdefault("random_state", seed)
        if kwargs["loss"] != "log_loss":
            raise ConfigurationError(
                f"logreg_sgd requires loss='log_loss', got {kwargs['loss']!r}."
            )
        return SGDClassifier(**kwargs)

    if model_name == "linear_svm_sgd":
        kwargs.setdefault("loss", "hinge")
        kwargs.setdefault("penalty", "l2")
        kwargs.setdefault("alpha", 1e-4)
        kwargs.setdefault("learning_rate", "optimal")
        kwargs.setdefault("average", True)
        kwargs.setdefault("random_state", seed)
        if kwargs["loss"] != "hinge":
            raise ConfigurationError(
                f"linear_svm_sgd requires loss='hinge', got {kwargs['loss']!r}."
            )
        return SGDClassifier(**kwargs)

    if model_name == "logreg_lbfgs":
        kwargs.setdefault("solver", "lbfgs")
        kwargs.setdefault("C", 1.0)
        kwargs.setdefault("max_iter", 200)
        kwargs.setdefault("random_state", seed)
        return LogisticRegression(**kwargs)

    if model_name == "linear_svc":
        kwargs.setdefault("C", 0.5)
        kwargs.setdefault("dual", "auto")
        kwargs.setdefault("max_iter", 1000)
        kwargs.setdefault("random_state", seed)
        return LinearSVC(**kwargs)

    if model_name == "random_forest":
        kwargs.setdefault("n_estimators", 80)
        kwargs.setdefault("max_depth", 24)
        kwargs.setdefault("min_samples_leaf", 2)
        kwargs.setdefault("max_features", "sqrt")
        kwargs.setdefault("n_jobs", 1)
        kwargs.setdefault("random_state", seed)
        return RandomForestClassifier(**kwargs)

    raise ConfigurationError(f"Unsupported model_name {model_name!r}.")


def build_classical_pipeline(config: ClassicalExperimentConfig) -> Any:
    """Build a scikit-learn ``Pipeline`` wrapping optional train-only scaling and the model.

    When ``config.scaler == 'none'``, ``'passthrough'`` preserves Phase 3's ``unit_scale``
    ``[0.0, 1.0]`` representation directly. When ``config.scaler == 'standard'``, a
    ``StandardScaler`` is fitted strictly on training data inside the pipeline.
    """
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler

    try:
        scaler_step: Any = StandardScaler() if config.scaler == "standard" else "passthrough"
        estimator = _build_estimator(config.model_name, config.hyperparameters, config.seed)
    except TypeError as exc:
        raise ConfigurationError(
            f"Invalid hyperparameters for {config.model_name!r}: {exc}"
        ) from exc
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid hyperparameter values for {config.model_name!r}: {exc}"
        ) from exc

    return Pipeline([("scaler", scaler_step), ("model", estimator)])


def get_pipeline_expected_features(pipeline: Any) -> int | None:
    """Return ``n_features_in_`` recorded on a fitted scikit-learn pipeline if present."""
    n_features = getattr(pipeline, "n_features_in_", None)
    if n_features is not None:
        return int(n_features)
    named_steps = getattr(pipeline, "named_steps", None)
    if isinstance(named_steps, dict):
        for step_name in ("scaler", "model"):
            step = named_steps.get(step_name)
            step_n = getattr(step, "n_features_in_", None)
            if step_n is not None:
                return int(step_n)
    return None
