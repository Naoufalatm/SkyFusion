"""Sampling utility for the SkyFusion transformer."""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import torch
import torch.nn.functional as F

from skyfusion.data.token_dataset import TokenSequenceDataset
from skyfusion.models.transformer import AutoregressiveTransformer, TransformerConfig, build_causal_mask
from skyfusion.train.train_transformer import TrainingConfig, load_config


def _load_state_dict(checkpoint: Path) -> dict:
    ckpt = torch.load(checkpoint, map_location="cpu")
    if "state_dict" in ckpt:
        return {k.replace("model.", ""): v for k, v in ckpt["state_dict"].items() if k.startswith("model.")}
    return ckpt


def _prepare_model(config: TrainingConfig, dataset: TokenSequenceDataset) -> AutoregressiveTransformer:
    meta = dataset.meta
    cfg = TransformerConfig(
        vocab_size=meta.codebook_size,
        d_model=config.transformer["d_model"],
        n_layer=config.transformer["n_layer"],
        n_head=config.transformer["n_head"],
        d_ff=config.transformer["d_ff"],
        dropout=config.transformer.get("dropout", 0.1),
        max_time=meta.hist_len + meta.pred_len,
        grid_h=meta.grid_h,
        grid_w=meta.grid_w,
        pad_token_id=meta.pad_token_id,
        pos_encoding=config.transformer.get("pos_encoding", "axial"),
        normalization=config.transformer.get("normalization", "LayerNorm"),
        rope_theta=config.transformer.get("rope_theta", 10000.0),
        qk_norm=config.transformer.get("qk_norm", False),
    )
    model = AutoregressiveTransformer(cfg)
    return model


def _time_spatial_indices(length: int, grid_h: int, grid_w: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    per_frame = grid_h * grid_w
    time_ids = torch.arange(length, dtype=torch.long) // per_frame
    row_ids = (torch.arange(length, dtype=torch.long) % per_frame) // grid_w
    col_ids = (torch.arange(length, dtype=torch.long) % per_frame) % grid_w
    return time_ids, row_ids, col_ids


def sample_autoregressive(
    model: AutoregressiveTransformer,
    context: torch.Tensor,
    *,
    steps: int,
    grid_h: int,
    grid_w: int,
    temperature: float,
    top_k: int,
    repetition_penalty: float,
    device: torch.device,
) -> torch.Tensor:
    model.eval()
    seq = context.clone().to(device)
    per_frame = grid_h * grid_w
    total_steps = steps * per_frame
    generated: List[int] = []

    for _ in range(total_steps):
        current = torch.cat([seq, torch.tensor(generated, device=device, dtype=seq.dtype)], dim=0)
        length = current.size(0)
        time_ids, row_ids, col_ids = _time_spatial_indices(length, grid_h, grid_w)
        time_ids = time_ids.to(device)
        row_ids = row_ids.to(device)
        col_ids = col_ids.to(device)
        input_ids = current.unsqueeze(0)
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        causal_mask = build_causal_mask(length, device)
        logits = model(
            input_ids,
            causal_mask=causal_mask,
            attention_mask=attention_mask,
            time_ids=time_ids.unsqueeze(0),
            row_ids=row_ids.unsqueeze(0),
            col_ids=col_ids.unsqueeze(0),
        )
        logits = logits[:, -1, :] / max(temperature, 1e-5)
        if repetition_penalty != 1.0:
            for token in set(generated):
                logits[:, token] /= repetition_penalty
        if top_k > 0:
            values, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            min_values = values[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_values, torch.full_like(logits, float("-inf")), logits)
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        generated.append(int(next_token.item()))

    full = torch.cat([seq, torch.tensor(generated, device=device, dtype=seq.dtype)], dim=0)
    return full


def main() -> None:
    parser = argparse.ArgumentParser(description="Sample from a trained SkyFusion transformer")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--ckpt", type=str, required=True)
    parser.add_argument("--data_root", type=str, required=True)
    parser.add_argument("--split", type=str, default="val")
    parser.add_argument("--num_samples", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=100)
    parser.add_argument("--repetition_penalty", type=float, default=1.1)
    parser.add_argument("--output", type=str, default="reports/samples")
    args = parser.parse_args()

    config = load_config(args.config)
    dataset = TokenSequenceDataset(args.data_root, args.split)
    model = _prepare_model(config, dataset)
    state_dict = _load_state_dict(Path(args.ckpt))
    model.load_state_dict(state_dict, strict=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    per_frame = dataset.meta.tokens_per_frame
    context_len = dataset.meta.hist_len * per_frame

    iterator = iter(dataset)
    samples: List[torch.Tensor] = []
    for _ in range(args.num_samples):
        sample = next(iterator).payload
        context = sample["full_sequence"][:context_len]
        generated = sample_autoregressive(
            model,
            context.to(device),
            steps=dataset.meta.pred_len,
            grid_h=dataset.meta.grid_h,
            grid_w=dataset.meta.grid_w,
            temperature=args.temperature,
            top_k=args.top_k,
            repetition_penalty=args.repetition_penalty,
            device=device,
        )
        samples.append(generated.cpu())

    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)
    for idx, sequence in enumerate(samples):
        torch.save(
            {
                "tokens": sequence,
                "hist_len": dataset.meta.hist_len,
                "pred_len": dataset.meta.pred_len,
                "grid_h": dataset.meta.grid_h,
                "grid_w": dataset.meta.grid_w,
            },
            output_dir / f"sample_{idx:03d}.pt",
        )


if __name__ == "__main__":
    main()
