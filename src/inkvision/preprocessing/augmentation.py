"""Identity-preserving training-only augmentation for future PyTorch CNN experiments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from inkvision.preprocessing.config import AugmentationConfig

if TYPE_CHECKING:
    import torch


class _AdditiveGaussianNoise:
    """Apply mild additive Gaussian noise and clamp back to ``[0.0, 1.0]``."""

    def __init__(self, std: float) -> None:
        self.std = std

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        import torch

        if self.std <= 0.0:
            return tensor
        return torch.clamp(tensor + torch.randn_like(tensor) * self.std, 0.0, 1.0)


def build_train_augmentation(config: AugmentationConfig):
    """Build a PyTorch transform pipeline for training samples, or ``None`` if disabled.

    Never applies horizontal or vertical flips so character identities are preserved.
    """
    if not config.enabled:
        return None

    from torchvision import transforms

    ops: list[object] = [
        transforms.RandomAffine(
            degrees=config.max_rotation_deg,
            translate=(config.max_translate_frac, config.max_translate_frac),
            scale=config.scale_range,
            fill=0.0,
        )
    ]
    if config.gaussian_noise_std > 0.0:
        ops.append(_AdditiveGaussianNoise(config.gaussian_noise_std))

    return transforms.Compose(ops)
