"""Evaluation metrics, group breakdown, and error analysis for classical ML baselines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from inkvision.data.idx import build_class_mapping_records, parse_mapping_file
from inkvision.exceptions import ConfigurationError, DatasetNotReadyError
from inkvision.models.classical.models import validate_label_array
from inkvision.models.classical.prediction import predict_batches
from inkvision.preprocessing.config import FLATTENED_FEATURES
from inkvision.preprocessing.pipeline import ImagePreprocessor

GROUPS: tuple[str, ...] = ("digit", "uppercase", "lowercase")
_AMBIGUOUS_DIGIT_LETTER_CLUSTERS: tuple[frozenset[str], ...] = (
    frozenset({"0", "O", "o"}),
    frozenset({"1", "I", "l"}),
    frozenset({"2", "Z", "z"}),
    frozenset({"5", "S", "s"}),
    frozenset({"6", "G", "b"}),
    frozenset({"8", "B"}),
    frozenset({"9", "g", "q"}),
)


def load_class_mapping_records(path: Path) -> list[dict[str, object]]:
    """Load validated EMNIST class-mapping records from JSON or official ``*-mapping.txt``."""
    resolved = Path(path)
    if not resolved.is_file():
        raise DatasetNotReadyError(f"Class mapping file not found: {resolved}")

    if resolved.suffix.lower() == ".json":
        payload = json.loads(resolved.read_text(encoding="utf-8"))
        classes = payload.get("classes")
        if not isinstance(classes, list) or not classes:
            raise ConfigurationError(f"Invalid class mapping JSON structure in {resolved}.")
        sorted_records = sorted(classes, key=lambda rec: int(rec["class_index"]))
        expected = list(range(len(sorted_records)))
        if [int(r["class_index"]) for r in sorted_records] != expected:
            raise ConfigurationError(
                f"Class indices in {resolved} must be contiguous from 0 to {len(expected) - 1}."
            )
        return sorted_records

    parsed = parse_mapping_file(resolved)
    return build_class_mapping_records(parsed, expected_classes=len(parsed))


def _is_ambiguous_digit_letter_pair(char_a: str, char_b: str, group_a: str, group_b: str) -> bool:
    if (group_a == "digit") == (group_b == "digit"):
        return False
    return any(
        char_a in cluster and char_b in cluster for cluster in _AMBIGUOUS_DIGIT_LETTER_CLUSTERS
    )


def _compute_group_metrics(
    cm: np.ndarray,
    per_class_precision: np.ndarray,
    per_class_recall: np.ndarray,
    per_class_f1: np.ndarray,
    per_class_support: np.ndarray,
    class_records: list[dict[str, object]],
) -> dict[str, dict[str, object]]:
    """Compute per-group accuracy, OvR macro precision/recall/F1, and error destination shares."""
    total_errors = int(cm.sum() - np.trace(cm))
    group_map = {int(rec["class_index"]): str(rec["group"]) for rec in class_records}
    group_indices: dict[str, list[int]] = {g: [] for g in GROUPS}
    for idx, grp in group_map.items():
        if grp in group_indices:
            group_indices[grp].append(idx)

    results: dict[str, dict[str, object]] = {}
    for grp in GROUPS:
        idxs = group_indices[grp]
        if not idxs:
            continue
        idx_arr = np.asarray(idxs, dtype=np.int64)
        support = int(per_class_support[idx_arr].sum())
        correct = int(cm[idx_arr, idx_arr].sum())
        errors = support - correct

        # Destination breakdown of errors originating from this true group.
        row_slice = cm[idx_arr, :]
        pred_dest: dict[str, int] = {g: 0 for g in GROUPS}
        for dst in GROUPS:
            dst_idxs = np.asarray(group_indices[dst], dtype=np.int64)
            if dst_idxs.size == 0:
                continue
            dst_sum = int(row_slice[:, dst_idxs].sum())
            if dst == grp:
                dst_sum -= correct
            pred_dest[dst] = dst_sum

        weights = per_class_support[idx_arr].astype(np.float64)
        weighted_f1 = (
            float(np.dot(per_class_f1[idx_arr], weights) / support) if support > 0 else 0.0
        )

        results[grp] = {
            "num_classes": len(idxs),
            "support": support,
            "correct": correct,
            "errors": errors,
            "accuracy": round(float(correct / support), 6) if support > 0 else 0.0,
            "error_share_of_all_errors": (
                round(float(errors / total_errors), 6) if total_errors > 0 else 0.0
            ),
            "ovr_macro_precision": round(float(per_class_precision[idx_arr].mean()), 6),
            "ovr_macro_recall": round(float(per_class_recall[idx_arr].mean()), 6),
            "ovr_macro_f1": round(float(per_class_f1[idx_arr].mean()), 6),
            "ovr_weighted_f1": round(weighted_f1, 6),
            "error_destinations": pred_dest,
        }
    return results


def _compute_error_breakdown(
    cm: np.ndarray,
    class_records: list[dict[str, object]],
    *,
    top_confused_k: int,
) -> tuple[list[dict[str, object]], dict[str, object]]:
    """Extract top confused off-diagonal character pairs and systematic error categories."""
    num_classes = cm.shape[0]
    char_by_idx = {int(rec["class_index"]): str(rec["character"]) for rec in class_records}
    group_by_idx = {int(rec["class_index"]): str(rec["group"]) for rec in class_records}
    row_sums = cm.sum(axis=1)

    off_diag = cm.copy()
    np.fill_diagonal(off_diag, 0)
    flat_nz = np.flatnonzero(off_diag)
    total_errors = int(off_diag.sum())

    case_errors = 0
    digit_letter_ambig_errors = 0
    same_group_other_errors = 0
    other_cross_group_errors = 0

    for flat_pos in flat_nz:
        t_idx = int(flat_pos // num_classes)
        p_idx = int(flat_pos % num_classes)
        count = int(off_diag[t_idx, p_idx])
        t_char, p_char = char_by_idx[t_idx], char_by_idx[p_idx]
        t_grp, p_grp = group_by_idx[t_idx], group_by_idx[p_idx]

        if t_char.lower() == p_char.lower() and t_grp != p_grp:
            case_errors += count
        elif _is_ambiguous_digit_letter_pair(t_char, p_char, t_grp, p_grp):
            digit_letter_ambig_errors += count
        elif t_grp == p_grp:
            same_group_other_errors += count
        else:
            other_cross_group_errors += count

    sorted_positions = flat_nz[np.argsort(-off_diag.ravel()[flat_nz])]
    top_pairs: list[dict[str, object]] = []
    for flat_pos in sorted_positions[:top_confused_k]:
        t_idx = int(flat_pos // num_classes)
        p_idx = int(flat_pos % num_classes)
        count = int(off_diag[t_idx, p_idx])
        t_char, p_char = char_by_idx[t_idx], char_by_idx[p_idx]
        t_grp, p_grp = group_by_idx[t_idx], group_by_idx[p_idx]
        true_support = int(row_sums[t_idx])
        top_pairs.append(
            {
                "true_class": t_idx,
                "true_char": t_char,
                "true_group": t_grp,
                "pred_class": p_idx,
                "pred_char": p_char,
                "pred_group": p_grp,
                "count": count,
                "rate_of_true_class": (
                    round(float(count / true_support), 6) if true_support > 0 else 0.0
                ),
                "share_of_all_errors": (
                    round(float(count / total_errors), 6) if total_errors > 0 else 0.0
                ),
                "is_case_pair": (t_char.lower() == p_char.lower() and t_grp != p_grp),
                "is_ambiguous_digit_letter": _is_ambiguous_digit_letter_pair(
                    t_char, p_char, t_grp, p_grp
                ),
            }
        )

    denom = float(total_errors) if total_errors > 0 else 1.0
    breakdown = {
        "total_errors": total_errors,
        "exact_case_pair_confusions": {
            "count": case_errors,
            "share_of_errors": round(case_errors / denom, 6) if total_errors else 0.0,
        },
        "ambiguous_digit_letter_confusions": {
            "count": digit_letter_ambig_errors,
            "share_of_errors": round(digit_letter_ambig_errors / denom, 6) if total_errors else 0.0,
        },
        "same_group_other_confusions": {
            "count": same_group_other_errors,
            "share_of_errors": round(same_group_other_errors / denom, 6) if total_errors else 0.0,
        },
        "other_cross_group_confusions": {
            "count": other_cross_group_errors,
            "share_of_errors": round(other_cross_group_errors / denom, 6) if total_errors else 0.0,
        },
    }
    return top_pairs, breakdown


def evaluate_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_records: list[dict[str, object]],
    *,
    split_name: str = "val",
    top_confused_k: int = 25,
    weakest_k: int = 15,
) -> tuple[dict[str, Any], np.ndarray]:
    """Compute genuine overall, per-class, per-group, and confusion metrics."""
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        precision_recall_fscore_support,
    )

    num_classes = len(class_records)
    if num_classes < 2:
        raise ConfigurationError(f"Expected at least 2 classes, got {num_classes}.")
    yt = validate_label_array(y_true, num_classes=num_classes)
    yp = validate_label_array(y_pred, expected_length=int(yt.shape[0]), num_classes=num_classes)

    label_ids = list(range(num_classes))
    target_names = [f"{int(rec['class_index']):02d}:{rec['character']}" for rec in class_records]

    acc = float(accuracy_score(yt, yp))
    p_cls, r_cls, f1_cls, sup_cls = precision_recall_fscore_support(
        yt,
        yp,
        labels=label_ids,
        average=None,
        zero_division=0,
    )
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        yt,
        yp,
        labels=label_ids,
        average="macro",
        zero_division=0,
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        yt,
        yp,
        labels=label_ids,
        average="weighted",
        zero_division=0,
    )
    cm = np.asarray(confusion_matrix(yt, yp, labels=label_ids), dtype=np.int64)
    report_text = str(
        classification_report(
            yt,
            yp,
            labels=label_ids,
            target_names=target_names,
            digits=4,
            zero_division=0,
        )
    )

    per_class: list[dict[str, object]] = []
    for rec in class_records:
        idx = int(rec["class_index"])
        per_class.append(
            {
                "class_index": idx,
                "character": str(rec["character"]),
                "group": str(rec["group"]),
                "precision": round(float(p_cls[idx]), 6),
                "recall": round(float(r_cls[idx]), 6),
                "f1": round(float(f1_cls[idx]), 6),
                "support": int(sup_cls[idx]),
            }
        )

    sorted_by_f1 = sorted(per_class, key=lambda item: (float(item["f1"]), float(item["recall"])))
    group_metrics = _compute_group_metrics(cm, p_cls, r_cls, f1_cls, sup_cls, class_records)
    top_pairs, error_breakdown = _compute_error_breakdown(
        cm, class_records, top_confused_k=top_confused_k
    )

    metrics: dict[str, Any] = {
        "split": split_name,
        "samples": int(yt.shape[0]),
        "num_classes": num_classes,
        "accuracy": round(acc, 6),
        "macro_precision": round(float(p_macro), 6),
        "macro_recall": round(float(r_macro), 6),
        "macro_f1": round(float(f1_macro), 6),
        "weighted_precision": round(float(p_weighted), 6),
        "weighted_recall": round(float(r_weighted), 6),
        "weighted_f1": round(float(f1_weighted), 6),
        "group_metrics": group_metrics,
        "error_breakdown": error_breakdown,
        "top_confused_pairs": top_pairs,
        "weakest_classes": sorted_by_f1[:weakest_k],
        "strongest_classes": list(reversed(sorted_by_f1[-min(10, num_classes) :])),
        "per_class": per_class,
        "classification_report_text": report_text,
    }
    return metrics, cm


def evaluate_model(
    pipeline: Any,
    images: np.ndarray,
    labels: np.ndarray,
    class_records: list[dict[str, object]],
    *,
    indices: np.ndarray | None = None,
    preprocessor: ImagePreprocessor | None = None,
    batch_size: int = 4096,
    split_name: str = "val",
    expected_features: int = FLATTENED_FEATURES,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    """Stream predictions for a fitted pipeline and compute full evaluation metrics."""
    order = np.arange(images.shape[0], dtype=np.int64) if indices is None else np.asarray(indices)
    y_true = np.asarray(labels[order], dtype=np.int64)
    y_pred = predict_batches(
        pipeline,
        images,
        indices=order,
        preprocessor=preprocessor,
        apply_orientation=False,
        batch_size=batch_size,
        expected_features=expected_features,
    )
    metrics, cm = evaluate_predictions(y_true, y_pred, class_records, split_name=split_name)
    return metrics, cm, y_true, y_pred
