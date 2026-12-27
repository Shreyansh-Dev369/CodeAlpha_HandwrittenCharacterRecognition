"""Consistent batched/single-image CNN prediction and latency benchmarking."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from inkvision.exceptions import ConfigurationError
from inkvision.models.cnn.architecture import InkVisionCNN
from inkvision.models.cnn.training import _uint8_batch_to_tensor
from inkvision.preprocessing.pipeline import ImagePreprocessor


@torch.no_grad()
def predict_cnn_batches(
    model: InkVisionCNN,
    images: np.ndarray,
    *,
    indices: np.ndarray | None = None,
    device: str | torch.device = "cpu",
    batch_size: int = 512,
    preprocessor: ImagePreprocessor | None = None,
) -> tuple[np.ndarray, float]:
    """Run batched CNN inference on oriented ``uint8`` images; return preds and ms/sample."""
    if batch_size <= 0:
        raise ConfigurationError("batch_size must be a positive integer.")
    prep = preprocessor or ImagePreprocessor()
    order = np.arange(images.shape[0], dtype=np.int64) if indices is None else np.asarray(indices)
    if order.ndim != 1 or order.size == 0:
        raise ConfigurationError("indices must be a non-empty 1D array.")

    target_device = torch.device(device)
    model.eval()
    model.to(target_device)

    preds = np.empty(order.shape[0], dtype=np.int64)
    cursor = 0
    t0 = time.perf_counter()
    for start in range(0, order.shape[0], batch_size):
        batch_idx = order[start : start + batch_size]
        xb = _uint8_batch_to_tensor(np.asarray(images[batch_idx]), prep).to(target_device)
        logits = model(xb)
        batch_preds = logits.argmax(dim=1).cpu().numpy().astype(np.int64)
        preds[cursor : cursor + batch_preds.shape[0]] = batch_preds
        cursor += batch_preds.shape[0]
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    return preds, float(elapsed_ms / order.shape[0])


@torch.no_grad()
def predict_cnn_single_image(
    model: InkVisionCNN,
    source: Path | str | Image.Image | np.ndarray,
    *,
    device: str | torch.device = "cpu",
    already_canonical: bool = False,
    preprocessor: ImagePreprocessor | None = None,
    class_records: list[dict[str, object]] | None = None,
    top_k: int = 5,
) -> dict[str, object]:
    """Preprocess one image via ``ImagePreprocessor`` and return Top-K CNN probabilities."""
    if top_k <= 0:
        raise ConfigurationError("top_k must be a positive integer.")
    prep = preprocessor or ImagePreprocessor()
    nchw = prep.preprocess_for_inference(source, already_canonical=already_canonical)
    tensor = torch.from_numpy(nchw).to(device)

    model.eval()
    t0 = time.perf_counter()
    logits = model(tensor)
    probs = torch.softmax(logits, dim=1)[0].cpu().numpy()
    latency_ms = (time.perf_counter() - t0) * 1000.0

    k = min(top_k, int(probs.shape[0]))
    order = np.argsort(-probs)[:k]
    pred_idx = int(order[0])

    char_map = (
        {int(r["class_index"]): str(r["character"]) for r in class_records}
        if class_records is not None
        else {}
    )
    group_map = (
        {int(r["class_index"]): str(r["group"]) for r in class_records}
        if class_records is not None
        else {}
    )

    return {
        "predicted_class": pred_idx,
        "predicted_character": char_map.get(pred_idx),
        "predicted_group": group_map.get(pred_idx),
        "confidence": float(probs[pred_idx]),
        "score_type": "probability",
        "latency_ms": round(latency_ms, 4),
        "top_k": [
            {
                "class_index": int(idx),
                "character": char_map.get(int(idx)),
                "group": group_map.get(int(idx)),
                "score": float(probs[int(idx)]),
            }
            for idx in order
        ],
    }


@torch.no_grad()
def benchmark_cnn_latency(
    model: InkVisionCNN,
    sample_batch: torch.Tensor,
    *,
    device: str | torch.device = "cpu",
    warmup: int = 5,
    repeats: int = 20,
) -> dict[str, float]:
    """Measure genuine single-sample and batched forward-pass latency in milliseconds."""
    target_device = torch.device(device)
    model.eval()
    model.to(target_device)

    batch = sample_batch.to(target_device)
    single = batch[:1]

    for _ in range(warmup):
        _ = model(single)
        _ = model(batch)
    if target_device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    for _ in range(repeats):
        _ = model(single)
    if target_device.type == "cuda":
        torch.cuda.synchronize()
    single_ms = ((time.perf_counter() - t0) * 1000.0) / repeats

    t1 = time.perf_counter()
    for _ in range(repeats):
        _ = model(batch)
    if target_device.type == "cuda":
        torch.cuda.synchronize()
    batch_total_ms = ((time.perf_counter() - t1) * 1000.0) / repeats

    return {
        "batch_size": int(batch.shape[0]),
        "single_image_ms": round(single_ms, 4),
        "batch_total_ms": round(batch_total_ms, 4),
        "batch_per_sample_ms": round(batch_total_ms / max(1, int(batch.shape[0])), 4),
    }
