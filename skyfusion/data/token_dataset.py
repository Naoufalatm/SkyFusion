"""Data pipeline for SkyFusion token autoregressive training."""
from __future__ import annotations

import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, Iterator, List, Mapping, MutableMapping, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import IterableDataset, get_worker_info


PAD_META_KEY = "pad_token_id"


@dataclass
class TokenMeta:
    """Metadata describing a token shard split."""

    codebook_size: int
    grid_h: int
    grid_w: int
    hist_len: int
    pred_len: int
    pad_token_id: int

    @property
    def tokens_per_frame(self) -> int:
        return self.grid_h * self.grid_w

    @property
    def context_tokens(self) -> int:
        return self.hist_len * self.tokens_per_frame

    @property
    def target_tokens(self) -> int:
        return self.pred_len * self.tokens_per_frame

    @property
    def total_tokens(self) -> int:
        return (self.hist_len + self.pred_len) * self.tokens_per_frame


def _load_meta(path: Path, fallback: Optional[TokenMeta] = None) -> TokenMeta:
    meta_path = path / "META.json"
    data: MutableMapping[str, int] = {}
    if meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)

    required = ["codebook_size", "grid_h", "grid_w", "hist_len", "pred_len"]
    missing = [k for k in required if k not in data]
    if missing and fallback is None:
        raise ValueError(f"Missing required metadata fields {missing} in {meta_path}")

    values = {k: data.get(k, getattr(fallback, k)) for k in required}

    pad_token_id = data.get(PAD_META_KEY, values["codebook_size"])

    return TokenMeta(
        codebook_size=int(values["codebook_size"]),
        grid_h=int(values["grid_h"]),
        grid_w=int(values["grid_w"]),
        hist_len=int(values["hist_len"]),
        pred_len=int(values["pred_len"]),
        pad_token_id=int(pad_token_id),
    )


def _discover_first_array(npz: Mapping[str, np.ndarray]) -> np.ndarray:
    for value in npz.values():
        if isinstance(value, np.ndarray):
            return value
    raise ValueError("No ndarray payload found in shard")


def _shard_paths(root: Path) -> List[Path]:
    return sorted(p for p in root.glob("*.npz") if p.is_file())


class TokenSequenceSample:
    """Container for a processed training example."""

    def __init__(self, payload: Mapping[str, torch.Tensor]):
        self.payload = payload

    def to(self, device: torch.device) -> "TokenSequenceSample":
        return TokenSequenceSample({k: v.to(device) for k, v in self.payload.items()})

    def __getitem__(self, key: str) -> torch.Tensor:
        return self.payload[key]


class TokenSequenceDataset(IterableDataset):
    """Streams token sequences from NPZ shards with minimal memory footprint."""

    def __init__(
        self,
        root: str | os.PathLike[str],
        split: str,
        *,
        meta_override: Optional[TokenMeta] = None,
        drop_remainder: bool = False,
    ) -> None:
        super().__init__()
        self.root = Path(root) / split
        if not self.root.exists():
            raise FileNotFoundError(f"Split directory {self.root} does not exist")
        base_meta = _load_meta(self.root.parent, fallback=meta_override)
        if meta_override is not None:
            base_meta = meta_override
        self._meta = base_meta
        self.drop_remainder = drop_remainder
        self._shards = _shard_paths(self.root)
        if not self._shards:
            raise FileNotFoundError(f"No shard files found under {self.root}")

    @property
    def meta(self) -> TokenMeta:
        return self._meta

    def _worker_shards(self) -> List[Path]:
        info = get_worker_info()
        if info is None:
            return self._shards
        return [p for i, p in enumerate(self._shards) if i % info.num_workers == info.id]

    def parse_shard(self, path: Path) -> Iterable[TokenSequenceSample]:
        shard = np.load(path, allow_pickle=False, mmap_mode="r")
        data = _discover_first_array(shard)
        if data.ndim == 4:
            # [N, T, H, W]
            n, t, h, w = data.shape
            if h != self.meta.grid_h or w != self.meta.grid_w:
                raise ValueError(
                    f"Shard {path} spatial dims {(h, w)} != meta {(self.meta.grid_h, self.meta.grid_w)}"
                )
            frames = data.reshape(n, t, -1)
        elif data.ndim == 3:
            # [T, H, W] assumed single sample
            t, h, w = data.shape
            frames = data.reshape(1, t, -1)
        elif data.ndim == 2:
            # [N, L]
            n, l = data.shape
            expected = (self.meta.hist_len + self.meta.pred_len) * self.meta.tokens_per_frame
            if l != expected:
                if self.drop_remainder and l < expected:
                    return []
                raise ValueError(
                    f"Shard {path} length {l} != expected {expected}; adjust hist/pred configuration"
                )
            frames = data.reshape(n, self.meta.hist_len + self.meta.pred_len, -1)
        else:
            raise ValueError(f"Unsupported shard ndim {data.ndim} in {path}")

        for sample in self._iter_frames(frames):
            yield TokenSequenceSample(sample)

    def _iter_frames(self, frames: np.ndarray) -> Iterable[Mapping[str, torch.Tensor]]:
        meta = self.meta
        total_steps = meta.hist_len + meta.pred_len
        if frames.shape[1] < total_steps:
            if self.drop_remainder:
                return []
            raise ValueError(
                f"Shard contains only {frames.shape[1]} frames; need {total_steps} (hist+pred)"
            )
        hist = meta.hist_len
        pred = meta.pred_len
        per_frame = meta.tokens_per_frame

        ctx_tokens = hist * per_frame
        total_tokens = total_steps * per_frame

        for row in frames:
            window = row[:total_steps, :]
            window = np.asarray(window, dtype=np.int64)
            context = window[:hist]
            target = window[hist : hist + pred]
            context_flat = context.reshape(-1)
            target_flat = target.reshape(-1)

            full = np.concatenate([context_flat, target_flat], axis=0)
            input_ids = full[:-1]
            labels = full[1:]

            loss_mask = np.ones_like(labels, dtype=bool)
            loss_mask[: max(ctx_tokens - 1, 0)] = False
            loss_mask[-1] = False

            labels_masked = labels.copy()
            labels_masked[~loss_mask] = meta.pad_token_id

            time_ids = np.repeat(np.arange(total_steps, dtype=np.int64), per_frame)[:-1]
            spatial = np.arange(per_frame, dtype=np.int64)
            row_ids = np.repeat(spatial // meta.grid_w, total_steps)[:-1]
            col_ids = np.repeat(spatial % meta.grid_w, total_steps)[:-1]

            attention_mask = np.ones_like(input_ids, dtype=np.int64)

            yield {
                "input_ids": torch.from_numpy(input_ids),
                "labels": torch.from_numpy(labels_masked),
                "loss_mask": torch.from_numpy(loss_mask.astype(np.bool_)),
                "attention_mask": torch.from_numpy(attention_mask),
                "time_ids": torch.from_numpy(time_ids),
                "row_ids": torch.from_numpy(row_ids),
                "col_ids": torch.from_numpy(col_ids),
                "full_sequence": torch.from_numpy(full),
                "metadata": torch.tensor(
                    [meta.codebook_size, meta.grid_h, meta.grid_w, meta.hist_len, meta.pred_len],
                    dtype=torch.int64,
                ),
            }

    def __iter__(self) -> Iterator[TokenSequenceSample]:
        shards = self._worker_shards()
        if not shards:
            return iter(())

        rng = np.random.default_rng()
        shard_indices = list(range(len(shards)))
        rng.shuffle(shard_indices)

        for idx in shard_indices:
            shard_path = shards[idx]
            yield from self.parse_shard(shard_path)


def collate_token_samples(batch: Sequence[TokenSequenceSample]) -> Dict[str, torch.Tensor]:
    if not batch:
        raise ValueError("Empty batch passed to collate")
    keys = batch[0].payload.keys()
    collated: Dict[str, List[torch.Tensor]] = {k: [] for k in keys if k != "metadata"}
    for sample in batch:
        for key, tensor in sample.payload.items():
            if key == "metadata":
                continue
            collated[key].append(tensor)

    batch_tensors: Dict[str, torch.Tensor] = {}
    for key, tensors in collated.items():
        batch_tensors[key] = torch.stack(tensors, dim=0)

    batch_tensors["loss_mask"] = batch_tensors["loss_mask"].to(torch.bool)
    batch_tensors["attention_mask"] = batch_tensors["attention_mask"].to(torch.bool)

    return batch_tensors


__all__ = [
    "TokenMeta",
    "TokenSequenceDataset",
    "TokenSequenceSample",
    "collate_token_samples",
]
