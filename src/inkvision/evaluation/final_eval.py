"""Final one-time official test evaluation helpers, freeze checks, and latency benchmarks."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from inkvision.exceptions import ArtifactError, ConfigurationError

DEFAULT_LOOKALIKE_CLUSTERS: tuple[tuple[str, ...], ...] = (
    ("0", "O", "o"),
    ("1", "I", "l"),
    ("5", "S", "s"),
    ("2", "Z", "z"),
)


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file using 1 MiB streaming reads."""
    resolved = Path(path)
    if not resolved.is_file():
        raise ArtifactError(f"File missing for SHA-256 hash: {resolved}")
    digest = hashlib.sha256()
    with resolved.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_single_shot_guard(
    report_path: Path,
    *,
    force_rerun_reason: str | None = None,
) -> None:
    """Prevent accidental repeated evaluations against the official test partition."""
    target = Path(report_path)
    if target.is_file() and not (force_rerun_reason and force_rerun_reason.strip()):
        raise ArtifactError(
            f"Final test report already exists at {target}. Repeated official test evaluation "
            "is blocked by experimental protocol. Pass an explicit force_rerun_reason only "
            "when correcting a documented implementation defect."
        )


def collect_cnn_logits(
    model: Any,
    images: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    device: str = "cpu",
    batch_size: int = 512,
    use_channels_last: bool = True,
) -> tuple[np.ndarray, float]:
    """Run deterministic batched CNN forward passes and return ``(N, C)`` float32 logits."""
    import torch

    if batch_size <= 0:
        raise ConfigurationError("batch_size must be a positive integer.")
    order = np.arange(images.shape[0], dtype=np.int64) if indices is None else np.asarray(indices)
    if order.ndim != 1 or order.size == 0:
        raise ConfigurationError("indices must be a non-empty 1D array.")

    target_device = torch.device(device)
    model.eval()
    model.to(target_device)
    if use_channels_last and target_device.type == "cpu":
        model.to(memory_format=torch.channels_last)

    chunks: list[np.ndarray] = []
    t0 = time.perf_counter()
    with torch.no_grad():
        for start in range(0, order.shape[0], batch_size):
            batch_idx = order[start : start + batch_size]
            raw = np.asarray(images[batch_idx], dtype=np.uint8)
            scaled = raw.astype(np.float32) * (1.0 / 255.0)
            xb = torch.from_numpy(np.ascontiguousarray(scaled[:, np.newaxis, :, :])).to(
                target_device
            )
            if use_channels_last and target_device.type == "cpu":
                xb = xb.to(memory_format=torch.channels_last)
            logits = model(xb).cpu().numpy().astype(np.float32, copy=False)
            chunks.append(logits)
    elapsed_seconds = time.perf_counter() - t0
    return np.concatenate(chunks, axis=0), float(elapsed_seconds)


def analyze_lookalike_clusters(
    cm: np.ndarray,
    class_records: list[dict[str, object]],
    *,
    clusters: tuple[tuple[str, ...], ...] = DEFAULT_LOOKALIKE_CLUSTERS,
) -> list[dict[str, object]]:
    """Measure exact directional and bidirectional confusion rates inside lookalike groups."""
    idx_by_char = {str(r["character"]): int(r["class_index"]) for r in class_records}
    row_sums = cm.sum(axis=1)
    results: list[dict[str, object]] = []

    for cluster in clusters:
        valid_chars = [ch for ch in cluster if ch in idx_by_char]
        if len(valid_chars) < 2:
            continue
        pairs: list[dict[str, object]] = []
        cluster_total = 0
        for t_char in valid_chars:
            t_idx = idx_by_char[t_char]
            support = int(row_sums[t_idx])
            for p_char in valid_chars:
                if t_char == p_char:
                    continue
                p_idx = idx_by_char[p_char]
                count = int(cm[t_idx, p_idx])
                cluster_total += count
                pairs.append(
                    {
                        "true_char": t_char,
                        "pred_char": p_char,
                        "count": count,
                        "true_support": support,
                        "rate_of_true_class": round(count / support, 6) if support else 0.0,
                    }
                )
        pairs.sort(key=lambda item: -int(item["count"]))
        results.append(
            {
                "cluster": "/".join(valid_chars),
                "total_confusions": cluster_total,
                "pairs": pairs,
            }
        )
    return results


def select_representative_misclassifications(
    images: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    confidences: np.ndarray,
    class_records: list[dict[str, object]],
    top_pairs: list[dict[str, object]],
    *,
    max_samples: int = 24,
) -> list[dict[str, object]]:
    """Collect real misclassified test specimens covering top actual confused pairs."""
    char_map = {int(r["class_index"]): str(r["character"]) for r in class_records}
    group_map = {int(r["class_index"]): str(r["group"]) for r in class_records}
    chosen: list[dict[str, object]] = []
    used_indices: set[int] = set()

    # Take up to 2 examples per top confused pair (highest-confidence mistakes are most revealing).
    for pair in top_pairs:
        if len(chosen) >= max_samples:
            break
        t_idx = int(pair["true_class"])
        p_idx = int(pair["pred_class"])
        matches = np.flatnonzero((y_true == t_idx) & (y_pred == p_idx))
        if matches.size == 0:
            continue
        order = matches[np.argsort(-confidences[matches])]
        picked = 0
        for pos in order:
            sample_idx = int(pos)
            if sample_idx in used_indices:
                continue
            used_indices.add(sample_idx)
            chosen.append(
                {
                    "test_index": sample_idx,
                    "true_class": t_idx,
                    "true_char": char_map[t_idx],
                    "true_group": group_map[t_idx],
                    "pred_class": p_idx,
                    "pred_char": char_map[p_idx],
                    "pred_group": group_map[p_idx],
                    "confidence": round(float(confidences[sample_idx]), 4),
                    "image": np.asarray(images[sample_idx], dtype=np.uint8),
                }
            )
            picked += 1
            if picked >= 2 or len(chosen) >= max_samples:
                break

    return chosen


def benchmark_callable_latency(
    fn_single: Callable[[], object],
    fn_batch: Callable[[], object],
    *,
    batch_size: int,
    warmup: int = 10,
    repeats_single: int = 50,
    repeats_batch: int = 25,
) -> dict[str, float | int]:
    """Measure warmed-up repeated single-item latency and batch throughput cleanly."""
    for _ in range(warmup):
        fn_single()
        fn_batch()

    single_times_ms: list[float] = []
    for _ in range(repeats_single):
        t0 = time.perf_counter()
        fn_single()
        single_times_ms.append((time.perf_counter() - t0) * 1000.0)

    batch_times_ms: list[float] = []
    for _ in range(repeats_batch):
        t0 = time.perf_counter()
        fn_batch()
        batch_times_ms.append((time.perf_counter() - t0) * 1000.0)

    single_arr = np.asarray(single_times_ms, dtype=np.float64)
    batch_arr = np.asarray(batch_times_ms, dtype=np.float64)
    mean_batch_ms = float(batch_arr.mean())
    throughput = (batch_size / (mean_batch_ms / 1000.0)) if mean_batch_ms > 0 else 0.0

    return {
        "batch_size": int(batch_size),
        "warmup_runs": int(warmup),
        "repeats_single": int(repeats_single),
        "repeats_batch": int(repeats_batch),
        "single_mean_ms": round(float(single_arr.mean()), 4),
        "single_median_ms": round(float(np.median(single_arr)), 4),
        "single_p95_ms": round(float(np.percentile(single_arr, 95)), 4),
        "batch_mean_ms": round(mean_batch_ms, 4),
        "batch_median_ms": round(float(np.median(batch_arr)), 4),
        "batch_p95_ms": round(float(np.percentile(batch_arr, 95)), 4),
        "batch_per_sample_ms": round(mean_batch_ms / max(1, batch_size), 4),
        "batch_throughput_samples_per_sec": round(float(throughput), 1),
    }


def write_json(path: Path, payload: dict[str, Any]) -> Path:
    """Write UTF-8 JSON with trailing newline."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return target
