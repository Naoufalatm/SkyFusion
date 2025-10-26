"""Optional PatchGAN discriminator head for refinement."""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class PatchGANConfig:
    in_channels: int = 3
    base_channels: int = 64
    n_layers: int = 3


class SpectralConv2d(nn.Conv2d):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        nn.utils.spectral_norm(self)


class PatchGANDiscriminator(nn.Module):
    def __init__(self, config: PatchGANConfig) -> None:
        super().__init__()
        layers = []
        in_channels = config.in_channels
        channels = config.base_channels
        for layer_idx in range(config.n_layers):
            out_channels = channels * (2 ** layer_idx)
            stride = 1 if layer_idx == config.n_layers - 1 else 2
            layers.append(
                SpectralConv2d(
                    in_channels,
                    out_channels,
                    kernel_size=4,
                    stride=stride,
                    padding=1,
                    bias=False,
                )
            )
            layers.append(nn.LeakyReLU(0.2, inplace=True))
            in_channels = out_channels
        layers.append(
            SpectralConv2d(in_channels, 1, kernel_size=3, stride=1, padding=1, bias=False)
        )
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def gan_losses(
    disc: PatchGANDiscriminator,
    real: torch.Tensor,
    fake: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    real_logits = disc(real)
    fake_logits = disc(fake)
    d_loss = F.relu(1.0 - real_logits).mean() + F.relu(1.0 + fake_logits).mean()
    g_loss = -fake_logits.mean()
    return d_loss, g_loss


__all__ = ["PatchGANDiscriminator", "PatchGANConfig", "gan_losses"]
