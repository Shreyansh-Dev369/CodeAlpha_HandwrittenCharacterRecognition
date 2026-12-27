"""Memory-safe training pipeline for classical ML baselines on flattened 784 features."""

from __future__ import annotations

import gc
import time
import tracemalloc
from dataclasses import dataclass
from typing import Any

import numpy as np

from inkvision.exceptions import ConfigurationError
from inkvision.models.classical.config import (
    ClassicalExperimentConfig,
    assert_train_val_isolation,
    create_stratified_subset,
    hash_indices,
    is_streaming_model,
)
from inkvision.models.classical.models import (
    build_classical_pipeline,
    validate_feature_matrix,
    validate_label_array,
)
from inkvision.preprocessing.dataset import create_train_val_indices, iter_flattened_batches
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.logging import get_logger
from inkvision.utils.seed import set_global_seed

logger = get_logger("models.classical.training")


@dataclass
class TrainingResult:
    """Outputs and provenance metadata from fitting one classical ML baseline."""

    pipeline: Any
    config: ClassicalExperimentConfig
    train_samples_total: int
    train_samples_fitted: int
    val_samples: int
    train_duration_seconds: float
    peak_python_heap_mb: float
    epochs_completed: int
    class_labels: np.ndarray
    train_indices_sha256: str
    val_indices_sha256: str
    fit_indices_sha256: str


def _materialize_flattened_subset(
    images: np.ndarray,
    labels: np.ndarray,
    indices: np.ndarray,
    *,
    preprocessor: ImagePreprocessor,
    batch_size: int,
    expected_features: int,
    num_classes: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Load and normalize a bounded subset of indices into contiguous ``float32`` arrays."""
    n = int(indices.shape[0])
    x_buf = np.empty((n, expected_features), dtype=np.float32)
    y_buf = np.empty(n, dtype=np.int64)
    cursor = 0
    for x_batch, y_batch in iter_flattened_batches(
        images,
        labels,
        indices=indices,
        preprocessor=preprocessor,
        batch_size=batch_size,
    ):
        batch_len = int(x_batch.shape[0])
        x_buf[cursor : cursor + batch_len] = validate_feature_matrix(
            x_batch, expected_features=expected_features
        )
        y_buf[cursor : cursor + batch_len] = validate_label_array(
            y_batch, expected_length=batch_len, num_classes=num_classes
        )
        cursor += batch_len
    return x_buf, y_buf


def _fit_dummy_streaming(
    pipeline: Any,
    labels: np.ndarray,
    fit_indices: np.ndarray,
    *,
    expected_features: int,
    num_classes: int,
) -> None:
    """Fit ``DummyClassifier`` on exact training labels without materializing full ``X``."""
    y_fit = validate_label_array(np.asarray(labels[fit_indices]), num_classes=num_classes)
    # DummyClassifier ignores feature values; fit a single zero column to avoid allocating
    # ~2 GB for 628k x 784 floats, then record the canonical feature width explicitly.
    dummy_x = np.zeros((y_fit.shape[0], 1), dtype=np.float32)
    if pipeline.named_steps["scaler"] != "passthrough":
        pipeline.named_steps["scaler"].fit(dummy_x)
    model = pipeline.named_steps["model"]
    model.fit(dummy_x, y_fit)
    model.n_features_in_ = expected_features


def _fit_streaming_pipeline(
    pipeline: Any,
    train_images: np.ndarray,
    train_labels: np.ndarray,
    fit_indices: np.ndarray,
    *,
    config: ClassicalExperimentConfig,
    preprocessor: ImagePreprocessor,
    class_labels: np.ndarray,
) -> int:
    """Fit a scaler (optional) and ``partial_fit`` estimator over mini-batches."""
    from scipy import sparse

    scaler = pipeline.named_steps["scaler"]
    model = pipeline.named_steps["model"]
    use_sparse = scaler == "passthrough"

    if not use_sparse:
        logger.info("Fitting StandardScaler strictly on %d train samples.", fit_indices.size)
        for x_batch, _ in iter_flattened_batches(
            train_images,
            train_labels,
            indices=fit_indices,
            preprocessor=preprocessor,
            batch_size=config.batch_size,
        ):
            validate_feature_matrix(x_batch, expected_features=config.expected_features)
            scaler.partial_fit(x_batch)

    rng = np.random.default_rng(config.seed)
    order = fit_indices.copy()
    epochs_done = 0

    for epoch in range(config.epochs):
        rng.shuffle(order)
        for step, (x_batch, y_batch) in enumerate(
            iter_flattened_batches(
                train_images,
                train_labels,
                indices=order,
                preprocessor=preprocessor,
                batch_size=config.batch_size,
            )
        ):
            validate_feature_matrix(x_batch, expected_features=config.expected_features)
            y_valid = validate_label_array(
                y_batch,
                expected_length=int(x_batch.shape[0]),
                num_classes=config.num_classes,
            )
            # EMNIST unit-scaled pixels are ~67% exact zero; CSR skips zero multiplications
            # while remaining mathematically identical to dense SGD updates.
            x_in: Any = (
                sparse.csr_matrix(x_batch, dtype=np.float64)
                if use_sparse
                else scaler.transform(x_batch)
            )
            if epoch == 0 and step == 0:
                model.partial_fit(x_in, y_valid, classes=class_labels)
            else:
                model.partial_fit(x_in, y_valid)
        epochs_done += 1
        logger.info(
            "[%s] Completed epoch %d/%d (%d train samples).",
            config.run_id,
            epochs_done,
            config.epochs,
            order.size,
        )

    return epochs_done


def train_classical_model(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    *,
    config: ClassicalExperimentConfig,
    train_indices: np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
    preprocessor: ImagePreprocessor | None = None,
    class_labels: np.ndarray | None = None,
) -> TrainingResult:
    """Train one classical ML baseline using only the official training partition.

    If ``train_indices`` and ``val_indices`` are omitted, this function reuses
    ``inkvision.preprocessing.dataset.create_train_val_indices`` to create the
    deterministic stratified split strictly inside ``train_labels``.
    """
    if train_images.shape[0] != train_labels.shape[0]:
        raise ConfigurationError(
            f"train_images ({train_images.shape[0]}) and train_labels ({train_labels.shape[0]}) "
            "must have the same length."
        )
    if (train_indices is None) != (val_indices is None):
        raise ConfigurationError("Provide both train_indices and val_indices, or neither.")

    prep = preprocessor or ImagePreprocessor()
    n_total = int(train_labels.shape[0])
    if train_indices is None or val_indices is None:
        tr_idx, va_idx = create_train_val_indices(
            train_labels,
            val_fraction=config.val_fraction,
            seed=config.seed,
        )
    else:
        tr_idx = np.asarray(train_indices, dtype=np.int64)
        va_idx = np.asarray(val_indices, dtype=np.int64)

    assert_train_val_isolation(tr_idx, va_idx, n_total)

    if config.train_subset_size is not None and config.train_subset_size < tr_idx.size:
        fit_idx = create_stratified_subset(
            tr_idx,
            train_labels,
            max_samples=config.train_subset_size,
            seed=config.seed,
        )
        logger.info(
            "[%s] Using deterministic stratified subset of %d / %d train samples.",
            config.run_id,
            fit_idx.size,
            tr_idx.size,
        )
    else:
        fit_idx = tr_idx

    classes = (
        np.arange(config.num_classes, dtype=np.int64)
        if class_labels is None
        else np.sort(np.unique(np.asarray(class_labels, dtype=np.int64)))
    )

    set_global_seed(config.seed, seed_torch=False)
    pipeline = build_classical_pipeline(config)

    was_tracing = tracemalloc.is_tracing()
    if not was_tracing:
        tracemalloc.start()
    tracemalloc.reset_peak()
    t0 = time.perf_counter()

    try:
        if config.model_name == "dummy_majority":
            _fit_dummy_streaming(
                pipeline,
                train_labels,
                fit_idx,
                expected_features=config.expected_features,
                num_classes=config.num_classes,
            )
            epochs_completed = 1
        elif is_streaming_model(config.model_name):
            epochs_completed = _fit_streaming_pipeline(
                pipeline,
                train_images,
                train_labels,
                fit_idx,
                config=config,
                preprocessor=prep,
                class_labels=classes,
            )
        else:
            x_fit, y_fit = _materialize_flattened_subset(
                train_images,
                train_labels,
                fit_idx,
                preprocessor=prep,
                batch_size=config.batch_size,
                expected_features=config.expected_features,
                num_classes=config.num_classes,
            )
            pipeline.fit(x_fit, y_fit)
            del x_fit, y_fit
            gc.collect()
            epochs_completed = 1
    finally:
        duration = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        if not was_tracing:
            tracemalloc.stop()

    return TrainingResult(
        pipeline=pipeline,
        config=config,
        train_samples_total=int(tr_idx.size),
        train_samples_fitted=int(fit_idx.size),
        val_samples=int(va_idx.size),
        train_duration_seconds=round(duration, 4),
        peak_python_heap_mb=round(peak_bytes / (1024.0 * 1024.0), 2),
        epochs_completed=epochs_completed,
        class_labels=classes,
        train_indices_sha256=hash_indices(tr_idx),
        val_indices_sha256=hash_indices(va_idx),
        fit_indices_sha256=hash_indices(fit_idx),
    )
