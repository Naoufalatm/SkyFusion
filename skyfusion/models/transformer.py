"""Decoder-only Transformer for SkyFusion tokens."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


PositionalEncodingType = Literal["sin", "rope", "axial"]
NormalizationType = Literal["LayerNorm", "RMSNorm"]


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.eps)
        return self.weight * x


@dataclass
class TransformerConfig:
    vocab_size: int
    d_model: int
    n_layer: int
    n_head: int
    d_ff: int
    dropout: float = 0.1
    max_time: int = 32
    grid_h: int = 16
    grid_w: int = 16
    pad_token_id: int = 0
    pos_encoding: PositionalEncodingType = "axial"
    normalization: NormalizationType = "LayerNorm"
    rope_theta: float = 10000.0
    qk_norm: bool = False


def build_norm(name: NormalizationType, dim: int) -> nn.Module:
    if name == "LayerNorm":
        return nn.LayerNorm(dim)
    if name == "RMSNorm":
        return RMSNorm(dim)
    raise ValueError(f"Unknown normalization {name}")


class AxialPositionalEmbedding(nn.Module):
    def __init__(self, max_time: int, grid_h: int, grid_w: int, dim: int) -> None:
        super().__init__()
        self.time_embed = nn.Embedding(max_time, dim)
        self.row_embed = nn.Embedding(grid_h, dim)
        self.col_embed = nn.Embedding(grid_w, dim)

    def forward(
        self,
        time_ids: torch.Tensor,
        row_ids: torch.Tensor,
        col_ids: torch.Tensor,
    ) -> torch.Tensor:
        return (
            self.time_embed(time_ids)
            + self.row_embed(row_ids)
            + self.col_embed(col_ids)
        )


def sinusoidal_embeddings(length: int, dim: int, device: torch.device) -> torch.Tensor:
    position = torch.arange(length, device=device, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, dim, 2, device=device, dtype=torch.float32)
        * -(torch.log(torch.tensor(10000.0, device=device)) / dim)
    )
    pe = torch.zeros(length, dim, device=device)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe


class RotaryEmbedding:
    def __init__(self, dim: int, theta: float = 10000.0) -> None:
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
        self.register_buffer("inv_freq", inv_freq)

    def get_embed(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        inv_freq = self.inv_freq.to(device)
        t = torch.arange(seq_len, device=device, dtype=inv_freq.dtype)
        freqs = torch.einsum("i,j->ij", t, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.to(dtype=dtype)

    def apply_rotary(self, q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        def rotate_half(x: torch.Tensor) -> torch.Tensor:
            x1, x2 = x.chunk(2, dim=-1)
            return torch.cat((-x2, x1), dim=-1)

        q_embed = (q * cos) + (rotate_half(q) * sin)
        k_embed = (k * cos) + (rotate_half(k) * sin)
        return q_embed, k_embed


class MultiheadAttention(nn.Module):
    def __init__(self, dim: int, heads: int, dropout: float, rope_theta: float, qk_norm: bool) -> None:
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.head_dim = dim // heads
        if dim % heads != 0:
            raise ValueError("d_model must be divisible by n_head")
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.q_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.k_norm = nn.LayerNorm(self.head_dim) if qk_norm else None
        self.rotary = RotaryEmbedding(self.head_dim, theta=rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        bsz, seq_len, _ = x.size()
        q = self.q_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seq_len, self.heads, self.head_dim).transpose(1, 2)

        dtype = q.dtype
        device = q.device
        cos_sin = self.rotary.get_embed(seq_len, device, dtype)
        cos = cos_sin.cos().unsqueeze(0).unsqueeze(0)
        sin = cos_sin.sin().unsqueeze(0).unsqueeze(0)
        q, k = self.rotary.apply_rotary(q, k, cos, sin)

        if self.q_norm is not None:
            q = self.q_norm(q)
            k = self.k_norm(k)

        attn_weights = torch.matmul(q, k.transpose(-2, -1)) / (self.head_dim ** 0.5)
        if mask is not None:
            attn_weights = attn_weights.masked_fill(mask == 0, float("-inf"))
        if key_padding_mask is not None:
            attn_weights = attn_weights.masked_fill(key_padding_mask[:, None, None, :] == 0, float("-inf"))
        attn_probs = F.softmax(attn_weights, dim=-1)
        attn_probs = self.dropout(attn_probs)
        attn_output = torch.matmul(attn_probs, v)
        attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, seq_len, self.dim)
        return self.out_proj(attn_output)


class TransformerBlock(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.attn = MultiheadAttention(
            dim=config.d_model,
            heads=config.n_head,
            dropout=config.dropout,
            rope_theta=config.rope_theta,
            qk_norm=config.qk_norm,
        )
        self.dropout = nn.Dropout(config.dropout)
        self.norm1 = build_norm(config.normalization, config.d_model)
        self.norm2 = build_norm(config.normalization, config.d_model)
        self.mlp = nn.Sequential(
            nn.Linear(config.d_model, config.d_ff),
            nn.GELU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.d_ff, config.d_model),
        )

    def forward(
        self,
        x: torch.Tensor,
        causal_mask: Optional[torch.Tensor],
        key_padding_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        residual = x
        attn_out = self.attn(x, mask=causal_mask, key_padding_mask=key_padding_mask)
        x = residual + self.dropout(attn_out)
        x = self.norm1(x)

        residual = x
        x = residual + self.dropout(self.mlp(x))
        x = self.norm2(x)
        return x


class AutoregressiveTransformer(nn.Module):
    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        self.config = config
        self.token_embed = nn.Embedding(config.vocab_size, config.d_model)
        if config.pos_encoding == "axial":
            self.pos_embed = AxialPositionalEmbedding(
                config.max_time, config.grid_h, config.grid_w, config.d_model
            )
        else:
            self.pos_embed = None
        self.dropout = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.norm = build_norm(config.normalization, config.d_model)
        self.lm_head = nn.Linear(config.d_model, config.vocab_size, bias=False)
        self._tie_weights()

    def _tie_weights(self) -> None:
        self.lm_head.weight = self.token_embed.weight

    def forward(
        self,
        input_ids: torch.Tensor,
        *,
        causal_mask: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        time_ids: Optional[torch.Tensor] = None,
        row_ids: Optional[torch.Tensor] = None,
        col_ids: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        x = self.token_embed(input_ids)
        if self.pos_embed is not None and time_ids is not None and row_ids is not None and col_ids is not None:
            x = x + self.pos_embed(time_ids, row_ids, col_ids)
        elif self.config.pos_encoding == "sin":
            seq_len = input_ids.size(1)
            pe = sinusoidal_embeddings(seq_len, self.config.d_model, input_ids.device)
            x = x + pe.unsqueeze(0)
        x = self.dropout(x)

        key_padding_mask = None
        if attention_mask is not None:
            key_padding_mask = attention_mask

        for block in self.blocks:
            x = block(x, causal_mask=causal_mask, key_padding_mask=key_padding_mask)
        x = self.norm(x)
        logits = self.lm_head(x)
        if return_hidden:
            return x, logits
        return logits


def build_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    mask = torch.ones(seq_len, seq_len, device=device, dtype=torch.bool)
    mask = torch.tril(mask)
    return mask


__all__ = [
    "AutoregressiveTransformer",
    "TransformerConfig",
    "build_causal_mask",
]
