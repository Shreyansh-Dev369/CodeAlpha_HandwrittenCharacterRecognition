"""Compact PyTorch CNN architecture, training, validation, checkpointing, and plots."""

from inkvision.models.cnn.architecture import (
    InkVisionCNN,
    build_cnn_model,
    count_parameters,
    validate_cnn_input,
)
from inkvision.models.cnn.checkpoint import (
    BEST_CHECKPOINT_FILENAME,
    CHECKPOINT_SCHEMA_VERSION,
    LAST_CHECKPOINT_FILENAME,
    MODEL_METADATA_FILENAME,
    load_cnn_checkpoint,
    load_cnn_for_inference,
    save_cnn_checkpoint,
    save_cnn_metadata_json,
)
from inkvision.models.cnn.config import (
    CNNArchitectureConfig,
    CNNTrainingConfig,
    compute_train_class_weights,
)
from inkvision.models.cnn.device import describe_device, resolve_device, should_enable_amp
from inkvision.models.cnn.prediction import (
    benchmark_cnn_latency,
    predict_cnn_batches,
    predict_cnn_single_image,
)
from inkvision.models.cnn.training import (
    CNNTrainingResult,
    EarlyStopping,
    apply_training_affine_batch,
    build_optimizer,
    build_scheduler,
    train_cnn_model,
    train_one_epoch,
    validate_one_epoch,
    write_history_files,
)

__all__ = [
    "BEST_CHECKPOINT_FILENAME",
    "CHECKPOINT_SCHEMA_VERSION",
    "LAST_CHECKPOINT_FILENAME",
    "MODEL_METADATA_FILENAME",
    "CNNArchitectureConfig",
    "CNNTrainingConfig",
    "CNNTrainingResult",
    "EarlyStopping",
    "InkVisionCNN",
    "apply_training_affine_batch",
    "benchmark_cnn_latency",
    "build_cnn_model",
    "build_optimizer",
    "build_scheduler",
    "compute_train_class_weights",
    "count_parameters",
    "describe_device",
    "load_cnn_checkpoint",
    "load_cnn_for_inference",
    "predict_cnn_batches",
    "predict_cnn_single_image",
    "resolve_device",
    "save_cnn_checkpoint",
    "save_cnn_metadata_json",
    "should_enable_amp",
    "train_cnn_model",
    "train_one_epoch",
    "validate_cnn_input",
    "validate_one_epoch",
    "write_history_files",
]
