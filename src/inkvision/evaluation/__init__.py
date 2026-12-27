"""Final evaluation metrics, temperature calibration, and diagnostic reporting."""

from inkvision.evaluation.calibration import (
    compute_calibration_metrics,
    compute_nll,
    fit_temperature_scaler,
    stable_softmax,
)
from inkvision.evaluation.final_eval import (
    DEFAULT_LOOKALIKE_CLUSTERS,
    analyze_lookalike_clusters,
    benchmark_callable_latency,
    collect_cnn_logits,
    ensure_single_shot_guard,
    select_representative_misclassifications,
    sha256_file,
    write_json,
)

__all__ = [
    "DEFAULT_LOOKALIKE_CLUSTERS",
    "analyze_lookalike_clusters",
    "benchmark_callable_latency",
    "collect_cnn_logits",
    "compute_calibration_metrics",
    "compute_nll",
    "ensure_single_shot_guard",
    "fit_temperature_scaler",
    "select_representative_misclassifications",
    "sha256_file",
    "stable_softmax",
    "write_json",
]
