"""Hardware detection and CPU/CUDA execution-device helpers for PyTorch."""

from __future__ import annotations

import torch

from inkvision.exceptions import ConfigurationError


def resolve_device(requested: str = "auto") -> torch.device:
    """Resolve ``'auto'``, ``'cpu'``, or ``'cuda'`` without assuming CUDA is available."""
    key = requested.strip().lower()
    if key == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if key == "cpu":
        return torch.device("cpu")
    if key == "cuda":
        if not torch.cuda.is_available():
            raise ConfigurationError(
                "CUDA device was requested, but torch.cuda.is_available() is False."
            )
        return torch.device("cuda")
    raise ConfigurationError(
        f"Unsupported device {requested!r}; expected 'auto', 'cpu', or 'cuda'."
    )


def should_enable_amp(use_amp: bool, device: torch.device) -> bool:
    """Enable mixed precision only when explicitly requested and running on CUDA."""
    return bool(use_amp and device.type == "cuda")


def describe_device(device: torch.device, *, use_amp: bool = False) -> dict[str, object]:
    """Return structured hardware/runtime metadata for experiment records."""
    cuda_available = bool(torch.cuda.is_available())
    device_name = "CPU"
    if device.type == "cuda" and cuda_available:
        device_name = str(torch.cuda.get_device_name(device.index or 0))
    return {
        "device_type": device.type,
        "device_str": str(device),
        "device_name": device_name,
        "cuda_available": cuda_available,
        "amp_enabled": should_enable_amp(use_amp, device),
        "torch_version": str(torch.__version__),
        "num_threads": int(torch.get_num_threads()),
        "mkldnn_available": bool(torch.backends.mkldnn.is_available()),
    }
