"""Probability calibration (temperature scaling) and reliability diagnostics."""

from __future__ import annotations

from typing import Any

import numpy as np

from inkvision.exceptions import ConfigurationError


def stable_softmax(logits: np.ndarray, *, temperature: float = 1.0) -> np.ndarray:
    """Compute numerically stable softmax probabilities with positive temperature scaling."""
    if temperature <= 0.0 or not np.isfinite(temperature):
        raise ConfigurationError(f"temperature must be positive and finite, got {temperature!r}.")
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0:
        raise ConfigurationError(f"Expected non-empty 2D logits array, got shape {arr.shape}.")
    scaled = arr / float(temperature)
    shifted = scaled - scaled.max(axis=1, keepdims=True)
    exp_vals = np.exp(shifted)
    return exp_vals / np.sum(exp_vals, axis=1, keepdims=True)


def compute_nll(probs: np.ndarray, y_true: np.ndarray, *, eps: float = 1e-12) -> float:
    """Compute mean negative log-likelihood (cross-entropy) from predicted probabilities."""
    yt = np.asarray(y_true, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    if p.shape[0] != yt.shape[0] or yt.size == 0:
        raise ConfigurationError("probs and y_true must have matching non-zero length.")
    chosen = np.clip(p[np.arange(yt.shape[0]), yt], eps, 1.0)
    return float(-np.mean(np.log(chosen)))


def fit_temperature_scaler(
    val_logits: np.ndarray,
    val_labels: np.ndarray,
    *,
    bounds: tuple[float, float] = (0.1, 10.0),
) -> float:
    """Fit a single temperature scalar ``T`` strictly on validation logits by minimizing NLL.

    Never pass official test logits or labels to this function.
    """
    from scipy.optimize import minimize_scalar

    logits_f64 = np.asarray(val_logits, dtype=np.float64)
    labels_i64 = np.asarray(val_labels, dtype=np.int64)
    if logits_f64.ndim != 2 or labels_i64.ndim != 1 or logits_f64.shape[0] != labels_i64.shape[0]:
        raise ConfigurationError("val_logits (N, C) and val_labels (N,) shapes must match.")
    if logits_f64.shape[0] == 0:
        raise ConfigurationError("Cannot fit temperature on empty validation logits.")
    if not np.isfinite(logits_f64).all():
        raise ConfigurationError("val_logits contain NaN or infinite values.")

    def _objective(temp: float) -> float:
        return compute_nll(stable_softmax(logits_f64, temperature=temp), labels_i64)

    result = minimize_scalar(_objective, bounds=bounds, method="bounded")
    if not result.success or not np.isfinite(result.x):
        raise ConfigurationError(f"Temperature optimization failed: {result.message}")
    return float(result.x)


def compute_calibration_metrics(
    probs: np.ndarray,
    y_true: np.ndarray,
    *,
    n_bins: int = 15,
) -> dict[str, Any]:
    """Compute ECE, MCE, NLL, multiclass Brier score, and reliability-diagram bins."""
    if n_bins <= 1:
        raise ConfigurationError(f"n_bins must be >= 2, got {n_bins}.")
    p = np.asarray(probs, dtype=np.float64)
    yt = np.asarray(y_true, dtype=np.int64)
    if p.ndim != 2 or yt.ndim != 1 or p.shape[0] != yt.shape[0] or yt.size == 0:
        raise ConfigurationError("Invalid probs/y_true shapes for calibration metrics.")

    n, num_classes = p.shape
    pred_labels = np.argmax(p, axis=1)
    confidences = p[np.arange(n), pred_labels]
    correct = pred_labels == yt

    # Multiclass Brier score: mean sum_c (p_c - y_c)^2
    row_sum_sq = np.sum(p * p, axis=1)
    true_prob = p[np.arange(n), yt]
    brier = float(np.mean(row_sum_sq - 2.0 * true_prob + 1.0))
    nll = compute_nll(p, yt)

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins: list[dict[str, float | int]] = []
    ece = 0.0
    mce = 0.0
    for idx in range(n_bins):
        lo, hi = float(edges[idx]), float(edges[idx + 1])
        mask = (confidences >= lo) & (confidences <= hi if idx == n_bins - 1 else confidences < hi)
        count = int(mask.sum())
        if count == 0:
            bins.append(
                {
                    "bin_index": idx,
                    "lower": round(lo, 4),
                    "upper": round(hi, 4),
                    "count": 0,
                    "avg_confidence": 0.0,
                    "accuracy": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        avg_conf = float(confidences[mask].mean())
        acc = float(correct[mask].mean())
        gap = abs(acc - avg_conf)
        ece += (count / n) * gap
        mce = max(mce, gap)
        bins.append(
            {
                "bin_index": idx,
                "lower": round(lo, 4),
                "upper": round(hi, 4),
                "count": count,
                "avg_confidence": round(avg_conf, 6),
                "accuracy": round(acc, 6),
                "gap": round(gap, 6),
            }
        )

    conf_correct = confidences[correct]
    conf_incorrect = confidences[~correct]
    return {
        "samples": int(n),
        "num_classes": int(num_classes),
        "n_bins": int(n_bins),
        "ece": round(float(ece), 6),
        "mce": round(float(mce), 6),
        "nll": round(float(nll), 6),
        "brier_score": round(float(brier), 6),
        "mean_confidence": round(float(confidences.mean()), 6),
        "mean_confidence_correct": round(float(conf_correct.mean()), 6)
        if conf_correct.size
        else 0.0,
        "median_confidence_correct": round(float(np.median(conf_correct)), 6)
        if conf_correct.size
        else 0.0,
        "mean_confidence_incorrect": round(float(conf_incorrect.mean()), 6)
        if conf_incorrect.size
        else 0.0,
        "median_confidence_incorrect": round(float(np.median(conf_incorrect)), 6)
        if conf_incorrect.size
        else 0.0,
        "bins": bins,
    }
