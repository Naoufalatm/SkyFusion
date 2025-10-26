"""PV nowcasting interface stub."""
from __future__ import annotations

from dataclasses import dataclass
import torch
import torch.nn.functional as F


@dataclass
class PVNowcasterConfig:
    horizons: int
    hidden_dim: int = 128


class PVNowcaster:
    """Placeholder PV nowcasting head.

    The implementation is intentionally minimal; downstream teams can replace
    the linear probe with a domain-specific model without changing the public
    API.
    """

    def __init__(self, config: PVNowcasterConfig) -> None:
        self.config = config
        self.projection = torch.nn.Linear(config.hidden_dim, config.horizons)

    def predict_pira(self, images_tplus: torch.Tensor) -> torch.Tensor:
        """Return placeholder PV forecasts.

        Args:
            images_tplus: Tensor shaped ``[B, T_pred, C, H, W]`` containing decoded
                future frames or related features.

        Returns:
            Tensor of shape ``[B, horizons]`` representing per-horizon estimates.
        """

        batch = images_tplus.shape[0]
        features = images_tplus.mean(dim=(-1, -2)).mean(dim=-1)
        if features.shape[-1] != self.config.hidden_dim:
            features = F.adaptive_avg_pool1d(features.unsqueeze(1), self.config.hidden_dim).squeeze(1)
        return self.projection(features)


__all__ = ["PVNowcaster", "PVNowcasterConfig"]
