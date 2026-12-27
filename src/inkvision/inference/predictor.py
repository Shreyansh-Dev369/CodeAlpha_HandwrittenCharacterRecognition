"""Production inference interface decoupled from training and classical ML dependencies."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image

from inkvision.exceptions import ArtifactError, ConfigurationError, InkVisionError
from inkvision.inference.schemas import (
    PredictionCandidate,
    PredictionResult,
    format_readable_character_name,
)
from inkvision.models.cnn.architecture import InkVisionCNN
from inkvision.models.cnn.checkpoint import (
    MODEL_METADATA_FILENAME,
    load_cnn_for_inference,
)
from inkvision.preprocessing.config import (
    PREPROCESSING_VERSION,
    NormalizationConfig,
    PreprocessingConfig,
)
from inkvision.preprocessing.pipeline import ImagePreprocessor
from inkvision.utils.paths import ProjectPaths

DEFAULT_MODEL_RELATIVE_DIR = Path("artifacts/models/cnn/best")
CALIBRATION_FILENAME = "calibration.json"

_CACHE_LOCK = threading.Lock()
_CACHED_PREDICTORS: dict[tuple[str, str, bool], InkVisionPredictor] = {}


def _build_preprocessor_from_metadata(prep_meta: dict[str, Any]) -> ImagePreprocessor:
    """Reconstruct the exact ``ImagePreprocessor`` recorded in the model metadata."""
    version = str(prep_meta.get("version", ""))
    if version != PREPROCESSING_VERSION:
        raise ArtifactError(
            f"Incompatible preprocessing version {version!r}; expected {PREPROCESSING_VERSION!r}."
        )
    norm_raw = prep_meta.get("normalization", {})
    norm_cfg = NormalizationConfig(
        mode=str(norm_raw.get("mode", "unit_scale")),
        mean=None if norm_raw.get("mean") is None else float(norm_raw["mean"]),
        std=None if norm_raw.get("std") is None else float(norm_raw["std"]),
        dtype=str(norm_raw.get("dtype", "float32")),
    )
    img_size_raw = prep_meta.get("image_size", [28, 28])
    cfg = PreprocessingConfig(
        version=version,
        image_size=(int(img_size_raw[0]), int(img_size_raw[1])),
        channels=int(prep_meta.get("channels", 1)),
        normalization=norm_cfg,
        canvas_content_box=int(prep_meta.get("canvas_content_box", 20)),
        invert_light_background=bool(prep_meta.get("invert_light_background", True)),
        crop_foreground_threshold=float(prep_meta.get("crop_foreground_threshold", 0.08)),
    )
    return ImagePreprocessor(cfg)


def _validate_and_load_calibration(
    calibration_path: Path,
    *,
    expected_checkpoint_sha256: str | None = None,
) -> tuple[float, dict[str, Any]]:
    """Load a validation-fitted temperature calibration JSON and verify provenance."""
    resolved = Path(calibration_path)
    if not resolved.is_file():
        raise ArtifactError(f"Calibration file does not exist: {resolved}")
    try:
        payload = json.loads(resolved.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ArtifactError(f"Corrupt calibration JSON at {resolved}: {exc}") from exc

    if not isinstance(payload, dict) or "temperature" not in payload:
        raise ArtifactError(f"Calibration JSON at {resolved} missing 'temperature'.")
    if payload.get("fitted_on_split") != "val":
        raise ArtifactError(
            f"Refusing calibration fitted on split={payload.get('fitted_on_split')!r}; "
            "calibration must be fitted strictly on 'val'."
        )
    if expected_checkpoint_sha256 is not None:
        recorded_sha = payload.get("checkpoint_sha256")
        if recorded_sha and recorded_sha != expected_checkpoint_sha256:
            raise ArtifactError(
                f"Calibration checksum mismatch: expected {expected_checkpoint_sha256}, "
                f"got {recorded_sha}."
            )
    temp = float(payload["temperature"])
    if not np.isfinite(temp) or temp <= 0.0:
        raise ArtifactError(f"Invalid calibration temperature: {temp!r}.")
    return temp, payload


def _check_is_blank_input(nchw: np.ndarray, mode: str) -> bool:
    if mode == "unit_scale":
        return bool(np.max(nchw) <= 1e-6)
    return bool(np.ptp(nchw) <= 1e-6)


class InkVisionPredictor:
    """Stable inference wrapper around the finalized ``InkVisionCNN`` artifact."""

    def __init__(
        self,
        model: InkVisionCNN,
        *,
        preprocessor: ImagePreprocessor,
        class_records: list[dict[str, object]],
        model_info: dict[str, Any],
        device: str | torch.device = "cpu",
        temperature: float = 1.0,
        calibrated: bool = False,
        use_channels_last: bool = True,
    ) -> None:
        if temperature <= 0.0 or not np.isfinite(temperature):
            raise ConfigurationError(f"temperature must be positive finite, got {temperature!r}.")
        if len(class_records) != model.config.num_classes:
            raise ArtifactError(
                f"class_records length ({len(class_records)}) != model outputs "
                f"({model.config.num_classes})."
            )

        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.model.eval()
        self.use_channels_last = bool(use_channels_last and self.device.type == "cpu")
        if self.use_channels_last:
            self.model.to(memory_format=torch.channels_last)

        self.preprocessor = preprocessor
        self.class_records = sorted(class_records, key=lambda r: int(r["class_index"]))
        self._char_by_idx = {int(r["class_index"]): str(r["character"]) for r in self.class_records}
        self._group_by_idx = {int(r["class_index"]): str(r["group"]) for r in self.class_records}
        self.temperature = float(temperature)
        self.calibrated = bool(calibrated)
        self.model_info = dict(model_info)
        self.model_name = str(model_info.get("model_name", "InkVisionCNN"))
        self.model_version = str(model_info.get("model_version", "1.0.0"))

    @classmethod
    def from_artifact_dir(
        cls,
        artifact_dir: Path | str | None = None,
        *,
        device: str = "cpu",
        num_threads: int | None = 4,
        calibration_path: Path | str | None = None,
        use_channels_last: bool = True,
        verify_checksum: bool = True,
        warmup: bool = True,
    ) -> InkVisionPredictor:
        """Load the finalized model artifact, preprocessing config, and optional calibration."""
        if device.strip().lower() == "cpu" and num_threads is not None:
            torch.set_num_threads(int(num_threads))
        resolved_dir = (
            ProjectPaths.from_root().root / DEFAULT_MODEL_RELATIVE_DIR
            if artifact_dir is None
            else Path(artifact_dir)
        )
        if not resolved_dir.is_dir():
            raise ArtifactError(f"Model artifact directory does not exist: {resolved_dir}")

        model, payload = load_cnn_for_inference(
            resolved_dir,
            device=device,
            expected_num_classes=None,
            verify_checksum=verify_checksum,
        )
        meta_path = resolved_dir / MODEL_METADATA_FILENAME
        meta: dict[str, Any] = {}
        if meta_path.is_file():
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ArtifactError(f"Corrupt model metadata JSON at {meta_path}: {exc}") from exc

        class_records = list(payload.get("class_records") or meta.get("class_records") or [])
        if not class_records:
            raise ArtifactError(f"No class_records found in artifact at {resolved_dir}.")

        prep_meta = dict(payload.get("preprocessing") or meta.get("preprocessing") or {})
        preprocessor = _build_preprocessor_from_metadata(prep_meta)

        ckpt_sha = meta.get("checkpoint_sha256")
        cal_file = (
            Path(calibration_path)
            if calibration_path is not None
            else resolved_dir / CALIBRATION_FILENAME
        )
        temperature = 1.0
        calibrated = False
        calibration_info: dict[str, Any] | None = None
        if calibration_path is not None or cal_file.is_file():
            temperature, calibration_info = _validate_and_load_calibration(
                cal_file,
                expected_checkpoint_sha256=None if ckpt_sha is None else str(ckpt_sha),
            )
            calibrated = True

        model_info: dict[str, Any] = {
            "model_name": str(meta.get("model_name", "InkVisionCNN")),
            "model_version": str(payload.get("model_version", meta.get("model_version", "1.0.0"))),
            "selected_from_run_id": meta.get("selected_from_run_id"),
            "checkpoint_sha256": ckpt_sha,
            "checkpoint_size_bytes": meta.get("checkpoint_size_bytes"),
            "total_params": int(payload.get("total_params", meta.get("total_params", 0))),
            "num_classes": int(model.config.num_classes),
            "preprocessing_version": preprocessor.config.version,
            "device": str(torch.device(device)),
            "use_channels_last": bool(use_channels_last and torch.device(device).type == "cpu"),
            "calibrated": calibrated,
            "temperature": temperature,
            "calibration_source": str(cal_file.name) if calibrated else None,
            "calibration_summary": calibration_info,
            "artifact_dir": str(resolved_dir),
        }

        predictor = cls(
            model,
            preprocessor=preprocessor,
            class_records=class_records,
            model_info=model_info,
            device=device,
            temperature=temperature,
            calibrated=calibrated,
            use_channels_last=use_channels_last,
        )
        if warmup:
            dummy = torch.zeros((1, model.config.in_channels, *model.config.image_size))
            if predictor.use_channels_last:
                dummy = dummy.to(memory_format=torch.channels_last)
            with torch.no_grad():
                _ = predictor.model(dummy.to(predictor.device))
        return predictor

    def _preprocess_source(
        self,
        source: Path | str | Image.Image | np.ndarray,
        *,
        already_canonical: bool,
    ) -> np.ndarray:
        if source is None:
            raise ConfigurationError("Image source must not be None.")
        if isinstance(source, (str, Path)) and not str(source).strip():
            raise ConfigurationError("Image path must not be empty.")
        try:
            nchw = self.preprocessor.preprocess_for_inference(
                source, already_canonical=already_canonical
            )
        except InkVisionError:
            raise
        except Exception as exc:
            raise ConfigurationError(f"Invalid image input: {exc}") from exc
        if not np.isfinite(nchw).all():
            raise ConfigurationError("Preprocessed image contains NaN or infinite values.")
        return nchw

    def _format_single_result(
        self,
        probs_row: np.ndarray,
        *,
        top_k: int,
        latency_ms: float,
        is_blank: bool,
    ) -> PredictionResult:
        k = min(top_k, int(probs_row.shape[0]))
        order = np.argsort(-probs_row)[:k]
        candidates: list[PredictionCandidate] = []
        for rank, raw_idx in enumerate(order, start=1):
            cls_idx = int(raw_idx)
            char = self._char_by_idx[cls_idx]
            group = self._group_by_idx[cls_idx]
            candidates.append(
                PredictionCandidate(
                    rank=rank,
                    class_index=cls_idx,
                    character=char,
                    readable_name=format_readable_character_name(char, group),
                    group=group,
                    confidence=float(probs_row[cls_idx]),
                    calibrated=self.calibrated,
                )
            )
        top1 = candidates[0]
        return PredictionResult(
            predicted_class=top1.class_index,
            predicted_character=top1.character,
            predicted_readable_name=top1.readable_name,
            predicted_group=top1.group,
            confidence=top1.confidence,
            calibrated=self.calibrated,
            temperature=self.temperature,
            top_k=tuple(candidates),
            latency_ms=latency_ms,
            is_blank_input=is_blank,
            model_name=self.model_name,
            model_version=self.model_version,
        )

    @torch.no_grad()
    def predict(
        self,
        source: Path | str | Image.Image | np.ndarray,
        *,
        already_canonical: bool = False,
        top_k: int = 5,
    ) -> PredictionResult:
        """Validate, preprocess, and classify a single image with Top-K ranked outputs."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ConfigurationError(f"top_k must be a positive integer, got {top_k!r}.")

        t0 = time.perf_counter()
        nchw = self._preprocess_source(source, already_canonical=already_canonical)
        is_blank = _check_is_blank_input(nchw, self.preprocessor.config.normalization.mode)
        tensor = torch.from_numpy(nchw).to(self.device)
        if self.use_channels_last:
            tensor = tensor.to(memory_format=torch.channels_last)
        logits = self.model(tensor)
        probs = torch.softmax(logits / self.temperature, dim=1)[0].cpu().numpy()
        latency_ms = (time.perf_counter() - t0) * 1000.0
        return self._format_single_result(
            probs, top_k=top_k, latency_ms=latency_ms, is_blank=is_blank
        )

    @torch.no_grad()
    def predict_batch(
        self,
        sources: Sequence[Path | str | Image.Image | np.ndarray],
        *,
        already_canonical: bool = False,
        top_k: int = 5,
    ) -> list[PredictionResult]:
        """Validate, preprocess, and classify a sequence of images in one batched pass."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k <= 0:
            raise ConfigurationError(f"top_k must be a positive integer, got {top_k!r}.")
        if len(sources) == 0:
            raise ConfigurationError("sources must contain at least one image.")

        t0 = time.perf_counter()
        processed = [
            self._preprocess_source(src, already_canonical=already_canonical) for src in sources
        ]
        blanks = [
            _check_is_blank_input(arr, self.preprocessor.config.normalization.mode)
            for arr in processed
        ]
        batch_np = np.ascontiguousarray(np.concatenate(processed, axis=0), dtype=np.float32)
        tensor = torch.from_numpy(batch_np).to(self.device)
        if self.use_channels_last:
            tensor = tensor.to(memory_format=torch.channels_last)
        logits = self.model(tensor)
        probs_batch = torch.softmax(logits / self.temperature, dim=1).cpu().numpy()
        per_sample_ms = ((time.perf_counter() - t0) * 1000.0) / len(sources)

        return [
            self._format_single_result(
                probs_batch[i], top_k=top_k, latency_ms=per_sample_ms, is_blank=blanks[i]
            )
            for i in range(len(sources))
        ]

    def get_model_info(self) -> dict[str, Any]:
        """Return metadata describing the loaded model, preprocessing, and calibration."""
        return dict(self.model_info)


def get_default_predictor(
    artifact_dir: Path | str | None = None,
    *,
    device: str = "cpu",
    num_threads: int | None = 4,
    use_channels_last: bool = True,
) -> InkVisionPredictor:
    """Return a cached ``InkVisionPredictor`` instance to avoid repeated model loading."""
    resolved = (
        (ProjectPaths.from_root().root / DEFAULT_MODEL_RELATIVE_DIR).resolve()
        if artifact_dir is None
        else Path(artifact_dir).resolve()
    )
    key = (str(resolved), device.strip().lower(), bool(use_channels_last))
    with _CACHE_LOCK:
        cached = _CACHED_PREDICTORS.get(key)
        if cached is None:
            cached = InkVisionPredictor.from_artifact_dir(
                resolved,
                device=device,
                num_threads=num_threads,
                use_channels_last=use_channels_last,
                verify_checksum=True,
                warmup=True,
            )
            _CACHED_PREDICTORS[key] = cached
        return cached


def clear_predictor_cache() -> None:
    """Clear cached predictor instances (useful for tests or artifact swaps)."""
    with _CACHE_LOCK:
        _CACHED_PREDICTORS.clear()
