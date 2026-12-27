"""Classical ML baselines: config, training, prediction, evaluation, persistence, and plots."""

from inkvision.models.classical.config import (
    STREAMING_MODELS,
    SUPPORTED_MODELS,
    VALID_SCALERS,
    ClassicalExperimentConfig,
    assert_train_val_isolation,
    create_stratified_subset,
    hash_indices,
    is_streaming_model,
)
from inkvision.models.classical.evaluation import (
    evaluate_model,
    evaluate_predictions,
    load_class_mapping_records,
)
from inkvision.models.classical.models import (
    build_classical_pipeline,
    get_pipeline_expected_features,
    validate_feature_matrix,
    validate_label_array,
)
from inkvision.models.classical.persistence import (
    ARTIFACT_SCHEMA_VERSION,
    METADATA_FILENAME,
    MODEL_FILENAME,
    ClassicalModelArtifact,
    load_classical_artifact,
    save_classical_artifact,
    verify_artifact_roundtrip,
)
from inkvision.models.classical.prediction import (
    predict_batches,
    predict_from_features,
    predict_single_image,
)
from inkvision.models.classical.tracking import (
    SUMMARY_CSV_FIELDS,
    collect_software_environment,
    load_dataset_manifest_summary,
    write_run_outputs,
    write_summary_csv,
)
from inkvision.models.classical.training import TrainingResult, train_classical_model

__all__ = [
    "ARTIFACT_SCHEMA_VERSION",
    "METADATA_FILENAME",
    "MODEL_FILENAME",
    "STREAMING_MODELS",
    "SUMMARY_CSV_FIELDS",
    "SUPPORTED_MODELS",
    "VALID_SCALERS",
    "ClassicalExperimentConfig",
    "ClassicalModelArtifact",
    "TrainingResult",
    "assert_train_val_isolation",
    "build_classical_pipeline",
    "collect_software_environment",
    "create_stratified_subset",
    "evaluate_model",
    "evaluate_predictions",
    "get_pipeline_expected_features",
    "hash_indices",
    "is_streaming_model",
    "load_class_mapping_records",
    "load_classical_artifact",
    "load_dataset_manifest_summary",
    "predict_batches",
    "predict_from_features",
    "predict_single_image",
    "save_classical_artifact",
    "train_classical_model",
    "validate_feature_matrix",
    "validate_label_array",
    "verify_artifact_roundtrip",
    "write_run_outputs",
    "write_summary_csv",
]
