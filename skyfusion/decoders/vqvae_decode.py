"""Utility functions for decoding token sequences with the frozen VQ-VAE decoder."""
from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional

import torch
import torch.nn as nn


class VQVAEWrapper:
    """Minimal interface around the frozen VQ-VAE decoder."""

    def __init__(self, checkpoint_path: str | Path, device: Optional[torch.device] = None) -> None:
        ckpt_path = Path(checkpoint_path)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"VQ-VAE checkpoint {ckpt_path} not found")
        package = torch.load(ckpt_path, map_location="cpu")
        if "decoder_state_dict" in package:
            state_dict = package["decoder_state_dict"]
        elif "state_dict" in package:
            state_dict = {k.replace("decoder.", ""): v for k, v in package["state_dict"].items() if k.startswith("decoder.")}
        else:
            raise KeyError("Checkpoint missing decoder weights")
        decoder = self._build_decoder(state_dict)
        decoder.load_state_dict(state_dict)
        decoder.eval()
        for param in decoder.parameters():
            param.requires_grad = False
        self.decoder = decoder.to(device or torch.device("cpu"))

    def _build_decoder(self, state_dict: dict) -> nn.Module:
        if "conv.weight" not in state_dict:
            raise ValueError("Decoder architecture reconstruction requires template weights")
        channels = state_dict["conv.weight"].shape[1]
        model = nn.Sequential(nn.ConvTranspose2d(channels, 3, kernel_size=4, stride=2, padding=1))
        return model

    @torch.inference_mode()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        return self.decoder(latents)


def tokens_to_latents(
    tokens: torch.Tensor,
    codebook: torch.Tensor,
    grid_h: int,
    grid_w: int,
) -> torch.Tensor:
    bsz, seq_len = tokens.shape
    total = grid_h * grid_w
    if seq_len % total != 0:
        raise ValueError("Sequence length must be divisible by spatial tokens per frame")
    frames = seq_len // total
    embeddings = codebook[tokens]
    latents = embeddings.view(bsz, frames, grid_h, grid_w, -1).permute(0, 1, 4, 2, 3)
    return latents


__all__ = ["VQVAEWrapper", "tokens_to_latents"]
