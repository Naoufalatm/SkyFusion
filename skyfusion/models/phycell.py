"""PhyCell-lite physics prior branch."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import math

import torch
import torch.nn as nn


@dataclass
class PhyCellConfig:
    channels: int
    kernel_size: int = 3
    alpha_init: float = 0.5
    tv_weight: float = 1e-4
    moment_weight: float = 1e-4


class PhyCellLite(nn.Module):
    """Lightweight physics-inspired residual branch operating on hidden states."""

    def __init__(self, config: PhyCellConfig) -> None:
        super().__init__()
        padding = config.kernel_size // 2
        self.depthwise = nn.Conv2d(
            config.channels,
            config.channels,
            kernel_size=config.kernel_size,
            padding=padding,
            groups=config.channels,
            bias=False,
        )
        nn.init.kaiming_uniform_(self.depthwise.weight, a=math.sqrt(5))
        self.alpha = nn.Parameter(torch.tensor(config.alpha_init).view(1, 1, 1, 1))
        self.config = config

    def forward(
        self,
        hidden: torch.Tensor,
        *,
        mask: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, h, w = hidden.shape
        x = hidden.view(b * t, c, h, w)
        residual = self.depthwise(x)
        residual = residual.view(b, t, c, h, w)
        alpha = torch.clamp(self.alpha.sigmoid(), 0.0, 1.0)
        refined = hidden + alpha * residual
        reg = self._regularization(residual, mask)
        return refined, reg

    def _regularization(self, residual: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
        if mask is not None:
            mask = mask.unsqueeze(2)  # [B, T, 1, H, W]
            residual = residual * mask
        tv = residual[..., 1:, :] - residual[..., :-1, :]
        tv = tv.abs().mean()
        moment = residual.mean(dim=(-2, -1)).abs().mean()
        reg = self.config.tv_weight * tv + self.config.moment_weight * moment
        return reg


__all__ = ["PhyCellLite", "PhyCellConfig"]
