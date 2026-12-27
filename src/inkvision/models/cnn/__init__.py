"""Compact PyTorch CNN architecture, training, validation, checkpointing, and plots."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from inkvision.models.cnn.config import (
    CNNArchitectureConfig,
    CNNTrainingConfig,
    compute_train_class_weights,
)

if TYPE_CHECKING:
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

_LAZY_SUBMODULES: dict[str, str] = {
    "InkVisionCNN": "inkvision.models.cnn.architecture",
    "build_cnn_model": "inkvision.models.cnn.architecture",
    "count_parameters": "inkvision.models.cnn.architecture",
    "validate_cnn_input": "inkvision.models.cnn.architecture",
    "BEST_CHECKPOINT_FILENAME": "inkvision.models.cnn.checkpoint",
    "CHECKPOINT_SCHEMA_VERSION": "inkvision.models.cnn.checkpoint",
    "LAST_CHECKPOINT_FILENAME": "inkvision.models.cnn.checkpoint",
    "MODEL_METADATA_FILENAME": "inkvision.models.cnn.checkpoint",
    "load_cnn_checkpoint": "inkvision.models.cnn.checkpoint",
    "load_cnn_for_inference": "inkvision.models.cnn.checkpoint",
    "save_cnn_checkpoint": "inkvision.models.cnn.checkpoint",
    "save_cnn_metadata_json": "inkvision.models.cnn.checkpoint",
    "describe_device": "inkvision.models.cnn.device",
    "resolve_device": "inkvision.models.cnn.device",
    "should_enable_amp": "inkvision.models.cnn.device",
    "benchmark_cnn_latency": "inkvision.models.cnn.prediction",
    "predict_cnn_batches": "inkvision.models.cnn.prediction",
    "predict_cnn_single_image": "inkvision.models.cnn.prediction",
    "CNNTrainingResult": "inkvision.models.cnn.training",
    "EarlyStopping": "inkvision.models.cnn.training",
    "apply_training_affine_batch": "inkvision.models.cnn.training",
    "build_optimizer": "inkvision.models.cnn.training",
    "build_scheduler": "inkvision.models.cnn.training",
    "train_cnn_model": "inkvision.models.cnn.training",
    "train_one_epoch": "inkvision.models.cnn.training",
    "validate_one_epoch": "inkvision.models.cnn.training",
    "write_history_files": "inkvision.models.cnn.training",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_SUBMODULES.get(name)
    if module_name is not None:
        import importlib

        module = importlib.import_module(module_name)
        return getattr(module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
