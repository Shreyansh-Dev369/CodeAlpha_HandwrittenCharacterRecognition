"""Reproducible PyTorch CNN training, validation, early stopping, and resume pipeline."""

from __future__ import annotations

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as f_nn
from torch.utils.data import DataLoader

from inkvision.exceptions import ArtifactError, ConfigurationError
from inkvision.models.classical.config import (
    assert_train_val_isolation,
    create_stratified_subset,
    hash_indices,
)
from inkvision.models.classical.evaluation import evaluate_predictions
from inkvision.models.cnn.architecture import InkVisionCNN, build_cnn_model, count_parameters
from inkvision.models.cnn.checkpoint import (
    BEST_CHECKPOINT_FILENAME,
    LAST_CHECKPOINT_FILENAME,
    MODEL_METADATA_FILENAME,
    load_cnn_checkpoint,
    save_cnn_checkpoint,
    save_cnn_metadata_json,
)
from inkvision.models.cnn.config import (
    CNNArchitectureConfig,
    CNNTrainingConfig,
    compute_train_class_weights,
)
from inkvision.models.cnn.device import describe_device, resolve_device, should_enable_amp
from inkvision.preprocessing.config import AugmentationConfig
from inkvision.preprocessing.dataset import create_train_val_indices
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.logging import get_logger
from inkvision.utils.seed import set_global_seed

logger = get_logger("models.cnn.training")

HISTORY_CSV_FIELDS: tuple[str, ...] = (
    "epoch",
    "train_loss",
    "train_accuracy",
    "val_loss",
    "val_accuracy",
    "val_macro_f1",
    "val_weighted_f1",
    "learning_rate",
    "epoch_duration_seconds",
    "is_best",
)


class EarlyStopping:
    """Track a validation metric and signal early stopping after ``patience`` stale epochs."""

    def __init__(
        self,
        *,
        metric: str = "macro_f1",
        patience: int = 3,
        min_delta: float = 1e-4,
    ) -> None:
        if metric not in ("macro_f1", "val_loss"):
            raise ConfigurationError(f"Unsupported early stopping metric {metric!r}.")
        if patience <= 0:
            raise ConfigurationError("patience must be positive.")
        if min_delta < 0:
            raise ConfigurationError("min_delta must be non-negative.")

        self.metric = metric
        self.patience = patience
        self.min_delta = min_delta
        self.mode = "max" if metric == "macro_f1" else "min"
        self.best_value: float = -math.inf if self.mode == "max" else math.inf
        self.best_epoch: int = 0
        self.stale_epochs: int = 0

    def is_improvement(self, value: float) -> bool:
        if self.mode == "max":
            return value > self.best_value + self.min_delta
        return value < self.best_value - self.min_delta

    def step(self, value: float, epoch: int) -> tuple[bool, bool]:
        """Update tracker; return ``(improved, should_stop)``."""
        improved = self.is_improvement(value)
        if improved:
            self.best_value = float(value)
            self.best_epoch = int(epoch)
            self.stale_epochs = 0
            return True, False
        self.stale_epochs += 1
        return False, self.stale_epochs >= self.patience

    def state_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "best_value": self.best_value,
            "best_epoch": self.best_epoch,
            "stale_epochs": self.stale_epochs,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.best_value = float(state["best_value"])
        self.best_epoch = int(state["best_epoch"])
        self.stale_epochs = int(state["stale_epochs"])


def build_optimizer(model: nn.Module, config: CNNTrainingConfig) -> torch.optim.Optimizer:
    """Create the configured PyTorch optimizer."""
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
        )
    if config.optimizer == "sgd":
        return torch.optim.SGD(
            model.parameters(),
            lr=config.learning_rate,
            momentum=config.momentum,
            weight_decay=config.weight_decay,
            nesterov=config.momentum > 0.0,
        )
    raise ConfigurationError(f"Unsupported optimizer {config.optimizer!r}.")


def build_scheduler(
    optimizer: torch.optim.Optimizer,
    config: CNNTrainingConfig,
) -> torch.optim.lr_scheduler.LRScheduler | torch.optim.lr_scheduler.ReduceLROnPlateau | None:
    """Create the configured learning-rate scheduler."""
    if config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(1, config.epochs),
            eta_min=config.learning_rate * 0.01,
        )
    if config.scheduler == "plateau":
        mode = "max" if config.early_stopping_metric == "macro_f1" else "min"
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=mode,
            factor=0.5,
            patience=1,
        )
    if config.scheduler == "none":
        return None
    raise ConfigurationError(f"Unsupported scheduler {config.scheduler!r}.")


def apply_training_affine_batch(
    images: torch.Tensor,
    config: AugmentationConfig,
    *,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Apply independent per-sample safe affine transforms strictly on training batches.

    Honors Phase 3 ``AugmentationConfig`` bounds with zero horizontal or vertical flips.
    """
    if not config.enabled:
        return images

    batch_size, _, height, width = images.shape
    device = images.device
    dtype = images.dtype

    max_rad = math.radians(config.max_rotation_deg)
    angles = (torch.rand(batch_size, device=device, generator=generator) * 2.0 - 1.0) * max_rad
    s_min, s_max = config.scale_range
    scales = torch.rand(batch_size, device=device, generator=generator) * (s_max - s_min) + s_min
    # grid_sample uses normalized [-1, 1] coordinates (width 2 spans the image).
    tx = (
        (torch.rand(batch_size, device=device, generator=generator) * 2.0 - 1.0)
        * config.max_translate_frac
        * 2.0
    )
    ty = (
        (torch.rand(batch_size, device=device, generator=generator) * 2.0 - 1.0)
        * config.max_translate_frac
        * 2.0
    )

    cos_a = torch.cos(angles) / scales
    sin_a = torch.sin(angles) / scales

    theta = torch.zeros((batch_size, 2, 3), device=device, dtype=dtype)
    theta[:, 0, 0] = cos_a
    theta[:, 0, 1] = -sin_a * (height / width)
    theta[:, 0, 2] = tx
    theta[:, 1, 0] = sin_a * (width / height)
    theta[:, 1, 1] = cos_a
    theta[:, 1, 2] = ty

    grid = f_nn.affine_grid(theta, size=list(images.size()), align_corners=False)
    augmented = f_nn.grid_sample(
        images,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    if config.gaussian_noise_std > 0.0:
        noise = (
            torch.randn(
                augmented.shape,
                device=device,
                dtype=dtype,
                generator=generator,
            )
            * config.gaussian_noise_std
        )
        augmented = torch.clamp(augmented + noise, 0.0, 1.0)
    return augmented


def _uint8_batch_to_tensor(raw_batch: np.ndarray, preprocessor: ImagePreprocessor) -> torch.Tensor:
    """Convert oriented ``(B, 28, 28)`` ``uint8`` batch into ``(B, 1, 28, 28)`` ``float32``."""
    norm_cfg = preprocessor.config.normalization
    scaled = raw_batch.astype(np.float32) * (1.0 / 255.0)
    if norm_cfg.mode == "standardize":
        scaled = (scaled - float(norm_cfg.mean)) / float(norm_cfg.std)  # type: ignore[arg-type]
    return torch.from_numpy(np.ascontiguousarray(scaled[:, np.newaxis, :, :]))


def train_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer,
    *,
    device: torch.device,
    images: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    indices: np.ndarray | None = None,
    loader: DataLoader | None = None,
    preprocessor: ImagePreprocessor | None = None,
    batch_size: int = 256,
    aug_config: AugmentationConfig | None = None,
    grad_clip_norm: float | None = 5.0,
    amp_enabled: bool = False,
    scaler: torch.amp.GradScaler | None = None,
    rng: np.random.Generator | None = None,
    torch_generator: torch.Generator | None = None,
) -> tuple[float, float]:
    """Run one training epoch using either a fast memmap slice iterator or a DataLoader."""
    if loader is None and (images is None or labels is None or indices is None):
        raise ConfigurationError("Provide either loader or (images, labels, indices).")

    model.train()
    prep = preprocessor or ImagePreprocessor()
    aug = aug_config or AugmentationConfig()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    def _step(xb: torch.Tensor, yb: torch.Tensor) -> None:
        nonlocal total_loss, total_correct, total_samples
        xb = xb.to(device, non_blocking=device.type == "cuda")
        yb = yb.to(device, non_blocking=device.type == "cuda")
        if aug.enabled:
            xb = apply_training_affine_batch(xb, aug, generator=torch_generator)
        if device.type == "cpu":
            xb = xb.to(memory_format=torch.channels_last)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(xb)
            loss = criterion(logits, yb)

        if not torch.isfinite(loss):
            raise ArtifactError(f"Encountered non-finite training loss: {loss.item()}.")

        if amp_enabled and scaler is not None:
            scaler.scale(loss).backward()
            if grad_clip_norm is not None:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip_norm is not None:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)
            optimizer.step()

        bs = int(yb.shape[0])
        total_loss += float(loss.item()) * bs
        total_correct += int((logits.argmax(dim=1) == yb).sum().item())
        total_samples += bs

    if loader is not None:
        for xb, yb in loader:
            _step(xb, yb.long())
    else:
        assert images is not None and labels is not None and indices is not None
        order = indices.copy()
        if rng is not None:
            rng.shuffle(order)
        for start in range(0, order.shape[0], batch_size):
            batch_idx = order[start : start + batch_size]
            raw = np.asarray(images[batch_idx])
            xb = _uint8_batch_to_tensor(raw, prep)
            yb = torch.from_numpy(np.asarray(labels[batch_idx], dtype=np.int64))
            _step(xb, yb)

    if total_samples == 0:
        raise ConfigurationError("Cannot train on an empty epoch.")
    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def validate_one_epoch(
    model: nn.Module,
    criterion: nn.Module,
    *,
    device: torch.device,
    images: np.ndarray | None = None,
    labels: np.ndarray | None = None,
    indices: np.ndarray | None = None,
    loader: DataLoader | None = None,
    preprocessor: ImagePreprocessor | None = None,
    batch_size: int = 512,
    amp_enabled: bool = False,
) -> tuple[float, np.ndarray, np.ndarray]:
    """Evaluate deterministically (no augmentation, no shuffle); return loss, y_true, y_pred."""
    if loader is None and (images is None or labels is None or indices is None):
        raise ConfigurationError("Provide either loader or (images, labels, indices).")

    model.eval()
    prep = preprocessor or ImagePreprocessor()
    total_loss = 0.0
    total_samples = 0
    y_true_parts: list[np.ndarray] = []
    y_pred_parts: list[np.ndarray] = []

    def _eval_batch(xb: torch.Tensor, yb: torch.Tensor) -> None:
        nonlocal total_loss, total_samples
        xb = xb.to(device, non_blocking=device.type == "cuda")
        yb = yb.to(device, non_blocking=device.type == "cuda")
        if device.type == "cpu":
            xb = xb.to(memory_format=torch.channels_last)
        with torch.amp.autocast(device_type=device.type, enabled=amp_enabled):
            logits = model(xb)
            loss = criterion(logits, yb)
        bs = int(yb.shape[0])
        total_loss += float(loss.item()) * bs
        total_samples += bs
        y_true_parts.append(yb.cpu().numpy().astype(np.int64, copy=False))
        y_pred_parts.append(logits.argmax(dim=1).cpu().numpy().astype(np.int64, copy=False))

    if loader is not None:
        for xb, yb in loader:
            _eval_batch(xb, yb.long())
    else:
        assert images is not None and labels is not None and indices is not None
        for start in range(0, indices.shape[0], batch_size):
            batch_idx = indices[start : start + batch_size]
            raw = np.asarray(images[batch_idx])
            xb = _uint8_batch_to_tensor(raw, prep)
            yb = torch.from_numpy(np.asarray(labels[batch_idx], dtype=np.int64))
            _eval_batch(xb, yb)

    if total_samples == 0:
        raise ConfigurationError("Cannot validate on an empty split.")
    return (
        total_loss / total_samples,
        np.concatenate(y_true_parts),
        np.concatenate(y_pred_parts),
    )


def _compute_quick_macro_f1(
    y_true: np.ndarray, y_pred: np.ndarray, num_classes: int
) -> tuple[float, float, float]:
    """Compute exact (accuracy, macro_f1, weighted_f1) via vectorized confusion counts."""
    acc = float(np.mean(y_true == y_pred))
    idx = y_true * num_classes + y_pred
    cm = np.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)
    tp = np.diag(cm).astype(np.float64)
    support = cm.sum(axis=1).astype(np.float64)
    pred_sum = cm.sum(axis=0).astype(np.float64)
    denom = support + pred_sum
    f1 = np.divide(2.0 * tp, denom, out=np.zeros_like(tp), where=denom > 0)
    macro_f1 = float(f1.mean())
    total_sup = float(support.sum())
    weighted_f1 = float(np.dot(f1, support) / total_sup) if total_sup > 0 else 0.0
    return acc, macro_f1, weighted_f1


def write_history_files(history: list[dict[str, Any]], exp_dir: Path) -> tuple[Path, Path]:
    """Save epoch-by-epoch training history to JSON and CSV."""
    out = Path(exp_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "training_history.json"
    json_path.write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")

    csv_path = out / "training_history.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(HISTORY_CSV_FIELDS))
        writer.writeheader()
        for row in history:
            writer.writerow({field: row.get(field) for field in HISTORY_CSV_FIELDS})
    return json_path, csv_path


@dataclass
class CNNTrainingResult:
    """Outputs of a completed or early-stopped CNN training run."""

    model: InkVisionCNN
    arch_config: CNNArchitectureConfig
    train_config: CNNTrainingConfig
    history: list[dict[str, Any]]
    best_epoch: int
    best_metric_name: str
    best_metric_value: float
    total_duration_seconds: float
    best_checkpoint_path: Path
    last_checkpoint_path: Path
    metadata_path: Path
    best_val_metrics: dict[str, Any]
    best_confusion_matrix: np.ndarray
    device_info: dict[str, object]
    split_metadata: dict[str, object]


def train_cnn_model(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    class_records: list[dict[str, object]],
    *,
    arch_config: CNNArchitectureConfig,
    train_config: CNNTrainingConfig,
    model_dir: Path,
    exp_dir: Path,
    train_indices: np.ndarray | None = None,
    val_indices: np.ndarray | None = None,
    preprocessor: ImagePreprocessor | None = None,
    dataset_manifest: dict[str, object] | None = None,
    software_environment: dict[str, object] | None = None,
    model_version: str = "1.0.0",
    resume: bool = False,
    overwrite: bool = False,
) -> CNNTrainingResult:
    """Train ``InkVisionCNN`` strictly on official train/val partitions with checkpointing."""
    if train_images.shape[0] != train_labels.shape[0]:
        raise ConfigurationError("train_images and train_labels must have equal length.")
    if (train_indices is None) != (val_indices is None):
        raise ConfigurationError("Provide both train_indices and val_indices, or neither.")
    if arch_config.num_classes != len(class_records):
        raise ConfigurationError(
            f"arch_config.num_classes ({arch_config.num_classes}) != "
            f"len(class_records) ({len(class_records)})."
        )

    out_model_dir = Path(model_dir)
    out_exp_dir = Path(exp_dir)
    best_ckpt_path = out_model_dir / BEST_CHECKPOINT_FILENAME
    last_ckpt_path = out_model_dir / LAST_CHECKPOINT_FILENAME
    meta_json_path = out_model_dir / MODEL_METADATA_FILENAME

    if not resume and not overwrite and best_ckpt_path.is_file() and meta_json_path.is_file():
        raise ArtifactError(
            f"Valid CNN checkpoint already exists in {out_model_dir}. "
            "Use resume=True to continue or overwrite=True to retrain."
        )

    if train_config.num_threads is not None:
        torch.set_num_threads(train_config.num_threads)

    device = resolve_device(train_config.device)
    amp_enabled = should_enable_amp(train_config.use_amp, device)
    device_info = describe_device(device, use_amp=train_config.use_amp)

    set_global_seed(train_config.seed, deterministic=False, seed_torch=True)
    prep = preprocessor or ImagePreprocessor()

    n_total = int(train_labels.shape[0])
    if train_indices is None or val_indices is None:
        tr_idx, va_idx = create_train_val_indices(
            train_labels,
            val_fraction=train_config.val_fraction,
            seed=train_config.seed,
        )
    else:
        tr_idx = np.asarray(train_indices, dtype=np.int64)
        va_idx = np.asarray(val_indices, dtype=np.int64)

    assert_train_val_isolation(tr_idx, va_idx, n_total)

    if train_config.train_subset_size is not None and train_config.train_subset_size < tr_idx.size:
        fit_idx = create_stratified_subset(
            tr_idx,
            train_labels,
            max_samples=train_config.train_subset_size,
            seed=train_config.seed,
        )
    else:
        fit_idx = tr_idx

    split_metadata: dict[str, object] = {
        "source_partition": "official_train",
        "official_train_total": n_total,
        "train_samples_pool": int(tr_idx.size),
        "train_samples_fitted": int(fit_idx.size),
        "val_samples": int(va_idx.size),
        "val_fraction": train_config.val_fraction,
        "strategy": "stratified (inkvision.preprocessing.dataset.create_train_val_indices)",
        "seed": train_config.seed,
        "train_indices_sha256": hash_indices(tr_idx),
        "fit_indices_sha256": hash_indices(fit_idx),
        "val_indices_sha256": hash_indices(va_idx),
        "official_test_accessed": False,
    }

    model = build_cnn_model(arch_config).to(device)
    if device.type == "cpu":
        # channels_last speeds up oneDNN/MKLDNN Conv2d kernels (~1.6x) with identical math.
        model = model.to(memory_format=torch.channels_last)
    total_params, trainable_params = count_parameters(model)
    logger.info(
        "[%s] InkVisionCNN initialized: params=%d (trainable=%d), device=%s, threads=%d, amp=%s",
        train_config.run_id,
        total_params,
        trainable_params,
        device_info["device_str"],
        device_info["num_threads"],
        amp_enabled,
    )

    class_weights_np = compute_train_class_weights(
        np.asarray(train_labels[fit_idx]),
        num_classes=arch_config.num_classes,
        power=train_config.class_weight_power,
    )
    weight_tensor = (
        torch.from_numpy(class_weights_np).to(device) if class_weights_np is not None else None
    )
    # Use unweighted CE for validation loss comparison consistency across runs.
    train_criterion = nn.CrossEntropyLoss(
        weight=weight_tensor,
        label_smoothing=train_config.label_smoothing,
    )
    val_criterion = nn.CrossEntropyLoss()

    optimizer = build_optimizer(model, train_config)
    scheduler = build_scheduler(optimizer, train_config)
    grad_scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled) if amp_enabled else None

    early_stopper = EarlyStopping(
        metric=train_config.early_stopping_metric,
        patience=train_config.early_stopping_patience,
        min_delta=train_config.early_stopping_min_delta,
    )

    history: list[dict[str, Any]] = []
    start_epoch = 1
    best_sha = ""

    if resume and last_ckpt_path.is_file():
        ckpt = load_cnn_checkpoint(
            last_ckpt_path,
            map_location=device,
            expected_num_classes=arch_config.num_classes,
        )
        model.load_state_dict(ckpt["model_state_dict"], strict=True)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if scheduler is not None and "scheduler_state_dict" in ckpt:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        history = list(ckpt.get("history", []))
        start_epoch = int(ckpt["epoch"]) + 1
        # Rebuild early stopping state from recorded history.
        for row in history:
            metric_key = (
                "val_macro_f1" if train_config.early_stopping_metric == "macro_f1" else "val_loss"
            )
            early_stopper.step(float(row[metric_key]), int(row["epoch"]))
        logger.info("[%s] Resumed from epoch %d.", train_config.run_id, start_epoch - 1)

    rng = np.random.default_rng(train_config.seed + start_epoch - 1)
    torch_gen = torch.Generator(device=device.type)
    torch_gen.manual_seed(train_config.seed + start_epoch - 1)
    prep_meta = prep.metadata()
    train_cfg_dict = train_config.to_dict()

    out_model_dir.mkdir(parents=True, exist_ok=True)
    out_exp_dir.mkdir(parents=True, exist_ok=True)

    t_run_start = time.perf_counter()
    for epoch in range(start_epoch, train_config.epochs + 1):
        t_ep0 = time.perf_counter()
        current_lr = float(optimizer.param_groups[0]["lr"])

        train_loss, train_acc = train_one_epoch(
            model,
            train_criterion,
            optimizer,
            device=device,
            images=train_images,
            labels=train_labels,
            indices=fit_idx,
            preprocessor=prep,
            batch_size=train_config.batch_size,
            aug_config=train_config.augmentation,
            grad_clip_norm=train_config.grad_clip_norm,
            amp_enabled=amp_enabled,
            scaler=grad_scaler,
            rng=rng,
            torch_generator=torch_gen,
        )
        val_loss, y_true, y_pred = validate_one_epoch(
            model,
            val_criterion,
            device=device,
            images=train_images,
            labels=train_labels,
            indices=va_idx,
            preprocessor=prep,
            batch_size=train_config.eval_batch_size,
            amp_enabled=amp_enabled,
        )
        val_acc, val_macro_f1, val_weighted_f1 = _compute_quick_macro_f1(
            y_true, y_pred, arch_config.num_classes
        )
        ep_duration = round(time.perf_counter() - t_ep0, 2)

        monitored = val_macro_f1 if train_config.early_stopping_metric == "macro_f1" else val_loss
        is_best, should_stop = early_stopper.step(monitored, epoch)

        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(monitored)
            else:
                scheduler.step()

        row: dict[str, Any] = {
            "epoch": epoch,
            "train_loss": round(train_loss, 6),
            "train_accuracy": round(train_acc, 6),
            "val_loss": round(val_loss, 6),
            "val_accuracy": round(val_acc, 6),
            "val_macro_f1": round(val_macro_f1, 6),
            "val_weighted_f1": round(val_weighted_f1, 6),
            "learning_rate": round(current_lr, 8),
            "epoch_duration_seconds": ep_duration,
            "is_best": is_best,
        }
        history.append(row)
        write_history_files(history, out_exp_dir)

        if is_best:
            _, best_sha = save_cnn_checkpoint(
                best_ckpt_path,
                model=model,
                epoch=epoch,
                best_metric=early_stopper.best_value,
                best_metric_name=train_config.early_stopping_metric,
                arch_config=arch_config,
                train_config_dict=train_cfg_dict,
                preprocessing_metadata=prep_meta,
                class_records=class_records,
                history=history,
                dataset_manifest=dataset_manifest,
                split_metadata=split_metadata,
                software_environment=software_environment,
                val_metrics_summary={
                    "val_loss": round(val_loss, 6),
                    "accuracy": round(val_acc, 6),
                    "macro_f1": round(val_macro_f1, 6),
                    "weighted_f1": round(val_weighted_f1, 6),
                },
                model_version=model_version,
                include_optimizer=False,
            )

        save_cnn_checkpoint(
            last_ckpt_path,
            model=model,
            epoch=epoch,
            best_metric=early_stopper.best_value,
            best_metric_name=train_config.early_stopping_metric,
            arch_config=arch_config,
            train_config_dict=train_cfg_dict,
            preprocessing_metadata=prep_meta,
            class_records=class_records,
            history=history,
            dataset_manifest=dataset_manifest,
            split_metadata=split_metadata,
            software_environment=software_environment,
            optimizer_state_dict=optimizer.state_dict(),
            scheduler_state_dict=scheduler.state_dict() if scheduler is not None else None,
            model_version=model_version,
            include_optimizer=True,
        )

        logger.info(
            "[%s] Epoch %d/%d (%.1fs) lr=%.6f | tr_loss=%.4f tr_acc=%.4f | "
            "va_loss=%.4f va_acc=%.4f macro_f1=%.4f weighted_f1=%.4f%s",
            train_config.run_id,
            epoch,
            train_config.epochs,
            ep_duration,
            current_lr,
            train_loss,
            train_acc,
            val_loss,
            val_acc,
            val_macro_f1,
            val_weighted_f1,
            " [BEST]" if is_best else "",
        )

        if should_stop:
            logger.info(
                "[%s] Early stopping triggered at epoch %d (best epoch=%d, %s=%.4f).",
                train_config.run_id,
                epoch,
                early_stopper.best_epoch,
                train_config.early_stopping_metric,
                early_stopper.best_value,
            )
            break

    total_duration = round(time.perf_counter() - t_run_start, 2)

    # Reload best checkpoint weights to run full validation metrics & error analysis.
    best_payload = load_cnn_checkpoint(
        best_ckpt_path,
        map_location=device,
        expected_num_classes=arch_config.num_classes,
    )
    model.load_state_dict(best_payload["model_state_dict"], strict=True)
    model.eval()

    best_val_loss, best_y_true, best_y_pred = validate_one_epoch(
        model,
        val_criterion,
        device=device,
        images=train_images,
        labels=train_labels,
        indices=va_idx,
        preprocessor=prep,
        batch_size=train_config.eval_batch_size,
        amp_enabled=amp_enabled,
    )
    best_metrics, best_cm = evaluate_predictions(
        best_y_true,
        best_y_pred,
        class_records,
        split_name="val",
    )
    best_metrics["val_loss"] = round(best_val_loss, 6)

    if not best_sha:
        from inkvision.models.cnn.checkpoint import _sha256_file

        best_sha = _sha256_file(best_ckpt_path)

    save_cnn_metadata_json(
        meta_json_path,
        checkpoint_path=best_ckpt_path,
        checkpoint_sha256=best_sha,
        model=model,
        epoch=early_stopper.best_epoch,
        best_metric=early_stopper.best_value,
        best_metric_name=train_config.early_stopping_metric,
        arch_config=arch_config,
        train_config_dict=train_cfg_dict,
        preprocessing_metadata=prep_meta,
        class_records=class_records,
        val_metrics_summary={
            "val_loss": round(best_val_loss, 6),
            "accuracy": best_metrics["accuracy"],
            "macro_precision": best_metrics["macro_precision"],
            "macro_recall": best_metrics["macro_recall"],
            "macro_f1": best_metrics["macro_f1"],
            "weighted_f1": best_metrics["weighted_f1"],
        },
        dataset_manifest=dataset_manifest,
        split_metadata=split_metadata,
        software_environment=software_environment,
        device_info=device_info,
        model_version=model_version,
    )

    return CNNTrainingResult(
        model=model,
        arch_config=arch_config,
        train_config=train_config,
        history=history,
        best_epoch=early_stopper.best_epoch,
        best_metric_name=train_config.early_stopping_metric,
        best_metric_value=early_stopper.best_value,
        total_duration_seconds=total_duration,
        best_checkpoint_path=best_ckpt_path,
        last_checkpoint_path=last_ckpt_path,
        metadata_path=meta_json_path,
        best_val_metrics=best_metrics,
        best_confusion_matrix=best_cm,
        device_info=device_info,
        split_metadata=split_metadata,
    )
