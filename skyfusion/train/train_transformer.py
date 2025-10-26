"""Training entrypoint for the SkyFusion Transformer."""
from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn.functional as F
import yaml
from lightning import LightningDataModule, LightningModule, Trainer, seed_everything
from lightning.pytorch.callbacks import LearningRateMonitor, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from skyfusion.data.token_dataset import (
    TokenMeta,
    TokenSequenceDataset,
    collate_token_samples,
)
from skyfusion.models.phycell import PhyCellConfig, PhyCellLite
from skyfusion.models.transformer import AutoregressiveTransformer, TransformerConfig, build_causal_mask


@dataclass
class OptimizerConfig:
    lr: float = 3e-4
    betas: tuple[float, float] = (0.9, 0.95)
    weight_decay: float = 0.1


@dataclass
class SchedulerConfig:
    warmup_steps: int = 2000
    max_steps: int = 200000
    cosine: bool = True


@dataclass
class DataConfig:
    data_root: str
    hist_len: Optional[int] = None
    pred_len: Optional[int] = None
    batch_size: int = 8
    num_workers: int = 8
    drop_last: bool = True


@dataclass
class TrainingConfig:
    data: DataConfig
    transformer: Dict[str, Any]
    optimizer: OptimizerConfig
    scheduler: SchedulerConfig
    precision: str = "bf16-mixed"
    grad_clip: float = 1.0
    accumulate_grad_batches: int = 1
    max_steps: int = 200000
    val_check_interval: float = 1000
    default_root_dir: str = "logs"
    ckpt_dir: str = "ckpts/transformer"
    seed: int = 42
    with_phycell: bool = False
    phycell: Optional[Dict[str, Any]] = None
    token_reduction: str = "none"
    token_reduction_kwargs: Dict[str, Any] = None


def load_config(path: str | Path) -> TrainingConfig:
    with Path(path).open("r", encoding="utf-8") as fp:
        raw = yaml.safe_load(fp)
    data_cfg = DataConfig(**raw["data"])
    optim_cfg = OptimizerConfig(**raw.get("optimizer", {}))
    sched_cfg = SchedulerConfig(**raw.get("sched", {}))
    transformer_cfg = raw["transformer"]
    return TrainingConfig(
        data=data_cfg,
        transformer=transformer_cfg,
        optimizer=optim_cfg,
        scheduler=sched_cfg,
        precision=raw.get("precision", "bf16-mixed"),
        grad_clip=raw.get("grad_clip", 1.0),
        accumulate_grad_batches=raw.get("accumulate_grad_batches", 1),
        max_steps=raw.get("max_steps", sched_cfg.max_steps),
        val_check_interval=raw.get("val_check_interval", 1000),
        default_root_dir=raw.get("default_root_dir", "logs"),
        ckpt_dir=raw.get("ckpt_dir", "ckpts/transformer"),
        seed=raw.get("seed", 42),
        with_phycell=raw.get("with_phycell", False),
        phycell=raw.get("phycell"),
        token_reduction=raw.get("token_reduction", "none"),
        token_reduction_kwargs=raw.get("token_reduction_kwargs"),
    )


class TokenDataModule(LightningDataModule):
    def __init__(self, cfg: DataConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self._meta: Optional[TokenMeta] = None

    @property
    def meta(self) -> TokenMeta:
        if self._meta is None:
            dataset = TokenSequenceDataset(self.cfg.data_root, "train")
            meta = dataset.meta
            if self.cfg.hist_len is not None or self.cfg.pred_len is not None:
                meta = TokenMeta(
                    codebook_size=meta.codebook_size,
                    grid_h=meta.grid_h,
                    grid_w=meta.grid_w,
                    hist_len=self.cfg.hist_len or meta.hist_len,
                    pred_len=self.cfg.pred_len or meta.pred_len,
                    pad_token_id=meta.pad_token_id,
                )
            self._meta = meta
        return self._meta

    def setup(self, stage: Optional[str] = None) -> None:
        root = self.cfg.data_root
        meta = self.meta
        self.train_dataset = TokenSequenceDataset(root, "train", meta_override=meta)
        self.val_dataset = TokenSequenceDataset(root, "val", meta_override=meta)
        self.test_dataset = TokenSequenceDataset(root, "test", meta_override=meta)

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_dataset,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_token_samples,
            pin_memory=True,
            drop_last=self.cfg.drop_last,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_dataset,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_token_samples,
            pin_memory=True,
            drop_last=False,
        )

    def test_dataloader(self) -> DataLoader:
        return DataLoader(
            self.test_dataset,
            batch_size=self.cfg.batch_size,
            num_workers=self.cfg.num_workers,
            collate_fn=collate_token_samples,
            pin_memory=True,
            drop_last=False,
        )


class TransformerModule(LightningModule):
    def __init__(
        self,
        config: TrainingConfig,
        meta: TokenMeta,
    ) -> None:
        super().__init__()
        self.save_hyperparameters(ignore=["meta"])
        model_cfg = TransformerConfig(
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
        self.model = AutoregressiveTransformer(model_cfg)
        self.meta = meta
        self.pad_token_id = meta.pad_token_id
        self.ignore_index = -100
        self.label_smoothing = config.transformer.get("label_smoothing", 0.1)
        self.learning_rate = config.optimizer.lr
        self.betas = config.optimizer.betas
        self.weight_decay = config.optimizer.weight_decay
        self.scheduler_cfg = config.scheduler
        self.max_steps = config.max_steps
        self.with_phycell = config.with_phycell
        self.token_reduction = config.token_reduction
        self.token_reduction_kwargs = config.token_reduction_kwargs or {}
        if self.with_phycell:
            phy_cfg = config.phycell or {}
            channels = phy_cfg.get("channels", model_cfg.d_model)
            self.phycell = PhyCellLite(
                PhyCellConfig(
                    channels=channels,
                    kernel_size=phy_cfg.get("kernel_size", 3),
                    alpha_init=phy_cfg.get("alpha_init", 0.5),
                    tv_weight=phy_cfg.get("tv_weight", 1e-4),
                    moment_weight=phy_cfg.get("moment_weight", 1e-4),
                )
            )
            self.phycell_reg_weight = phy_cfg.get("reg_weight", 1e-3)
        else:
            self.phycell = None
            self.phycell_reg_weight = 0.0

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        causal_mask = build_causal_mask(batch["input_ids"].size(1), batch["input_ids"].device)
        need_hidden = self.with_phycell or self.token_reduction != "none"
        outputs = self.model(
            batch["input_ids"],
            causal_mask=causal_mask,
            attention_mask=batch["attention_mask"],
            time_ids=batch.get("time_ids"),
            row_ids=batch.get("row_ids"),
            col_ids=batch.get("col_ids"),
            return_hidden=need_hidden,
        )
        if need_hidden:
            hidden, _ = outputs
            hidden = self._apply_token_reduction(hidden, batch)
            if self.with_phycell and self.phycell is not None:
                hidden, self._phycell_reg = self._apply_phycell(hidden, batch)
            else:
                self._phycell_reg = torch.tensor(0.0, device=hidden.device)
            logits = self.model.lm_head(hidden)
        else:
            logits = outputs
            self._phycell_reg = torch.tensor(0.0, device=logits.device)
        return logits

    def _apply_token_reduction(self, hidden: torch.Tensor, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if self.token_reduction == "none":
            return hidden
        # Placeholder for future token reduction strategies. Currently returns identity.
        return hidden

    def _apply_phycell(self, hidden: torch.Tensor, batch: Dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, hidden_dim = hidden.shape
        device = hidden.device
        total_steps = self.meta.hist_len + self.meta.pred_len
        grid_h, grid_w = self.meta.grid_h, self.meta.grid_w
        per_frame = grid_h * grid_w
        pad = torch.zeros(bsz, 1, hidden_dim, device=device)
        hidden_full = torch.cat([hidden, pad], dim=1)
        hidden_frames = hidden_full.view(bsz, total_steps, grid_h, grid_w, hidden_dim).permute(0, 1, 4, 2, 3)
        mask_full = torch.cat(
            [batch["attention_mask"].to(device=device), torch.zeros(bsz, 1, device=device, dtype=torch.bool)],
            dim=1,
        )
        frame_mask = mask_full.view(bsz, total_steps, grid_h, grid_w)
        target_hidden = hidden_frames[:, self.meta.hist_len :, :, :, :]
        target_mask = frame_mask[:, self.meta.hist_len :, :, :]
        refined, reg = self.phycell(target_hidden, mask=target_mask)
        hidden_frames[:, self.meta.hist_len :, :, :, :] = refined
        hidden_frames = hidden_frames.permute(0, 1, 3, 4, 2)
        hidden_flat = hidden_frames.reshape(bsz, total_steps * per_frame, hidden_dim)
        trimmed = hidden_flat[:, :seq_len, :]
        return trimmed, reg

    def _compute_metrics(self, logits: torch.Tensor, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        labels = batch["labels"].clone()
        mask = batch["loss_mask"].bool()
        labels[~mask] = self.ignore_index
        loss = F.cross_entropy(
            logits.view(-1, logits.size(-1)),
            labels.view(-1),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )
        with torch.no_grad():
            valid_mask = mask.view(-1)
            preds = torch.argmax(logits, dim=-1)
            labels_full = batch["labels"].view(-1)
            preds_flat = preds.view(-1)
            correct = (preds_flat == labels_full) & valid_mask
            accuracy = correct.float().sum() / valid_mask.float().sum().clamp_min(1.0)
            probs = F.softmax(logits, dim=-1)
            log_probs = torch.log(probs + 1e-8)
            entropy = -(probs * log_probs).sum(dim=-1)
            entropy = (entropy * mask).sum() / mask.float().sum().clamp_min(1.0)
            pad_preds = (preds == self.pad_token_id) & mask
            pad_ratio = pad_preds.float().sum() / mask.float().sum().clamp_min(1.0)
            unique_tokens = torch.unique(preds[mask]).numel()
        metrics = {
            "loss": loss,
            "accuracy": accuracy,
            "bits_per_token": loss / math.log(2),
            "entropy": entropy,
            "pad_ratio": pad_ratio,
            "unique_tokens": torch.tensor(float(unique_tokens), device=logits.device),
        }
        if self.with_phycell:
            metrics["phycell_reg"] = self._phycell_reg
        return metrics

    def training_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> torch.Tensor:
        logits = self.forward(batch)
        metrics = self._compute_metrics(logits, batch)
        self.log("train/loss", metrics["loss"], prog_bar=True, on_step=True, on_epoch=True)
        self.log("train/accuracy", metrics["accuracy"], prog_bar=False, on_step=True, on_epoch=True)
        self.log("train/bpt", metrics["bits_per_token"], on_step=True, on_epoch=True)
        self.log("train/entropy", metrics["entropy"], on_step=True, on_epoch=True)
        self.log("train/pad_ratio", metrics["pad_ratio"], on_step=True, on_epoch=True)
        self.log("train/unique_tokens", metrics["unique_tokens"], on_step=True, on_epoch=True)
        loss = metrics["loss"]
        if self.with_phycell:
            loss = loss + self.phycell_reg_weight * metrics.get("phycell_reg", torch.tensor(0.0, device=loss.device))
            self.log(
                "train/phycell_reg",
                metrics.get("phycell_reg", torch.tensor(0.0, device=loss.device)),
                on_step=True,
                on_epoch=True,
            )
        self.log("train/loss_total", loss, on_step=True, on_epoch=True, prog_bar=False)
        return loss

    def validation_step(self, batch: Dict[str, torch.Tensor], batch_idx: int) -> None:
        logits = self.forward(batch)
        metrics = self._compute_metrics(logits, batch)
        for key, value in metrics.items():
            self.log(f"val/{key}", value, prog_bar=(key == "loss"), on_step=False, on_epoch=True, sync_dist=True)

    def configure_optimizers(self):
        optimizer = AdamW(
            self.parameters(),
            lr=self.learning_rate,
            betas=self.betas,
            weight_decay=self.weight_decay,
        )

        def lr_lambda(step: int) -> float:
            if step < self.scheduler_cfg.warmup_steps:
                return max(step, 1) / float(self.scheduler_cfg.warmup_steps)
            if not self.scheduler_cfg.cosine:
                return 1.0
            progress = (step - self.scheduler_cfg.warmup_steps) / max(
                1, self.scheduler_cfg.max_steps - self.scheduler_cfg.warmup_steps
            )
            progress = min(max(progress, 0.0), 1.0)
            return 0.5 * (1.0 + math.cos(math.pi * progress))

        scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)
        return {
            "optimizer": optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval": "step",
                "frequency": 1,
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the SkyFusion transformer")
    parser.add_argument("--config", type=str, required=True, help="Path to YAML config")
    args = parser.parse_args()

    config = load_config(args.config)
    seed_everything(config.seed, workers=True)

    data_module = TokenDataModule(config.data)
    data_module.setup()
    meta = data_module.meta

    model = TransformerModule(config, meta)

    ckpt_dir = Path(config.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    logger = CSVLogger(save_dir=config.default_root_dir, name="transformer")
    callbacks = [
        ModelCheckpoint(
            dirpath=str(ckpt_dir),
            save_top_k=1,
            monitor="val/loss",
            mode="min",
            filename="transformer-{step}",
        ),
        LearningRateMonitor(logging_interval="step"),
    ]

    trainer = Trainer(
        accelerator="auto",
        precision=config.precision,
        max_steps=config.max_steps,
        accumulate_grad_batches=config.accumulate_grad_batches,
        gradient_clip_val=config.grad_clip,
        val_check_interval=config.val_check_interval,
        logger=logger,
        callbacks=callbacks,
        default_root_dir=config.default_root_dir,
    )

    trainer.fit(model, datamodule=data_module)


if __name__ == "__main__":
    main()
