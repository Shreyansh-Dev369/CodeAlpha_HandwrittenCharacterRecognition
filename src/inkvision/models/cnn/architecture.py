"""Compact PyTorch CNN architecture tailored for 28x28 grayscale EMNIST ByClass."""

from __future__ import annotations

import torch
from torch import nn

from inkvision.exceptions import ConfigurationError
from inkvision.models.cnn.config import CNNArchitectureConfig


def _conv_block(
    in_ch: int,
    out_ch: int,
    *,
    use_batch_norm: bool,
) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1, bias=not use_batch_norm)
    ]
    if use_batch_norm:
        layers.append(nn.BatchNorm2d(out_ch))
    layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)


def validate_cnn_input(
    inputs: torch.Tensor,
    *,
    expected_channels: int = 1,
    expected_size: tuple[int, int] = (28, 28),
) -> None:
    """Validate input batch tensor shape, dtype, and finiteness before forward pass."""
    if not isinstance(inputs, torch.Tensor):
        raise ConfigurationError(f"Expected torch.Tensor input, got {type(inputs).__name__}.")
    if inputs.ndim != 4:
        raise ConfigurationError(
            f"Expected 4D tensor (N, C, H, W), got shape {tuple(inputs.shape)}."
        )
    if inputs.shape[0] == 0:
        raise ConfigurationError("Input batch must contain at least one sample.")
    if inputs.shape[1] != expected_channels:
        raise ConfigurationError(
            f"Expected {expected_channels} input channel(s), got {inputs.shape[1]}."
        )
    if (int(inputs.shape[2]), int(inputs.shape[3])) != expected_size:
        actual = (int(inputs.shape[2]), int(inputs.shape[3]))
        raise ConfigurationError(f"Expected spatial size {expected_size}, got {actual}.")
    if not inputs.is_floating_point():
        raise ConfigurationError(f"Expected floating-point tensor, got dtype {inputs.dtype}.")
    if not torch.isfinite(inputs).all():
        raise ConfigurationError("Input tensor contains NaN or infinite values.")


class InkVisionCNN(nn.Module):
    """Three-stage compact CNN mapping ``(N, 1, 28, 28)`` images to ``62`` class logits.

    Design rationale:
    - Stage 1 (32 ch, two 3x3 convs -> 14x14) captures local stroke orientation and edges.
    - Stage 2 (64 ch, two 3x3 convs -> 7x7) captures loops, crossings, and corners.
    - Stage 3 (128 ch, 3x3 conv -> 3x3 spatial grid) retains top/bottom and left/right
      geometry required to distinguish ``b/d/p/q``, ``6/9``, ``i/j``, and ``n/u``.
    - Adaptive average pooling fixes the head input at ``3x3`` so no brittle shape math
      leaks outside the model definition.
    """

    def __init__(self, config: CNNArchitectureConfig | None = None) -> None:
        super().__init__()
        self.config = config or CNNArchitectureConfig()
        c1, c2, c3 = self.config.channels
        d1, d2, d3 = self.config.convs_per_stage
        bn = self.config.use_batch_norm

        def _stage(in_ch: int, out_ch: int, num_convs: int) -> list[nn.Module]:
            blocks = [_conv_block(in_ch, out_ch, use_batch_norm=bn)]
            for _ in range(num_convs - 1):
                blocks.append(_conv_block(out_ch, out_ch, use_batch_norm=bn))
            return blocks

        self.features = nn.Sequential(
            # Stage 1: (N, 1, 28, 28) -> (N, c1, 14, 14)
            *_stage(self.config.in_channels, c1, d1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=self.config.dropout_conv)
            if self.config.dropout_conv > 0
            else nn.Identity(),
            # Stage 2: (N, c1, 14, 14) -> (N, c2, 7, 7)
            *_stage(c1, c2, d2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout2d(p=min(0.5, self.config.dropout_conv * 1.5))
            if self.config.dropout_conv > 0
            else nn.Identity(),
            # Stage 3: (N, c2, 7, 7) -> (N, c3, 3, 3)
            *_stage(c2, c3, d3),
            nn.AdaptiveAvgPool2d((3, 3)),
        )

        flat_dim = c3 * 3 * 3
        head_layers: list[nn.Module] = [
            nn.Flatten(),
            nn.Linear(flat_dim, self.config.head_dim, bias=not bn),
        ]
        if bn:
            head_layers.append(nn.BatchNorm1d(self.config.head_dim))
        head_layers.append(nn.ReLU(inplace=True))
        if self.config.dropout_head > 0:
            head_layers.append(nn.Dropout(p=self.config.dropout_head))
        head_layers.append(nn.Linear(self.config.head_dim, self.config.num_classes))
        self.classifier = nn.Sequential(*head_layers)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.BatchNorm2d, nn.BatchNorm1d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Linear):
                nn.init.kaiming_uniform_(module.weight, nonlinearity="relu")
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        validate_cnn_input(
            x,
            expected_channels=self.config.in_channels,
            expected_size=self.config.image_size,
        )
        feat = self.features(x)
        return self.classifier(feat)


def count_parameters(model: nn.Module) -> tuple[int, int]:
    """Return ``(total_parameters, trainable_parameters)``."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return int(total), int(trainable)


def build_cnn_model(config: CNNArchitectureConfig | None = None) -> InkVisionCNN:
    """Instantiate ``InkVisionCNN`` from an architecture config."""
    return InkVisionCNN(config=config)
