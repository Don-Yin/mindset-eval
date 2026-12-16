import os
import logging
from pathlib import Path
from typing import Callable, Literal

import torch
import torch.nn as nn
import lightning.pytorch as pl
from torchmetrics import Accuracy, R2Score
from src.layer_spec import (
    resolve_layer_targets,
    extract_stream_tensor,
    sanitize_key_for_module_dict,
)


logging.basicConfig(level=logging.INFO)
_logger = logging.getLogger(__name__)


class AttentivePooler(nn.Module):
    """Single-query cross-attention pooler mapping (B, N, D) tokens -> (B, D).

    Also accepts 4D spatial maps (B, C, H, W) by reshaping to (B, H*W, C).
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int = 8,
        qkv_bias: bool = True,
    ) -> None:
        super().__init__()
        while embed_dim % num_heads != 0 and num_heads > 1:
            num_heads -= 1
        self.query_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        nn.init.trunc_normal_(self.query_token, std=0.02)
        self.norm_q = nn.LayerNorm(embed_dim)
        self.norm_kv = nn.LayerNorm(embed_dim)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=embed_dim,
            num_heads=num_heads,
            bias=qkv_bias,
            batch_first=True,
        )
        self.norm_out = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            # (B, C, H, W) -> (B, H*W, C)
            x = x.flatten(2).transpose(1, 2)
        q = self.norm_q(self.query_token.expand(x.shape[0], -1, -1))
        kv = self.norm_kv(x)
        pooled, _ = self.cross_attn(q, kv, kv, need_weights=False)
        return self.norm_out(q + pooled).squeeze(1)


class MeanTokenPooler(nn.Module):
    """Mean-pools (B, N, D) token sequences or (B, C, H, W) spatial maps -> (B, D)."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 3:
            return x.mean(dim=1)
        if x.ndim == 4:
            return x.mean(dim=(2, 3))
        return x.flatten(1)


def resolve_penultimate_layer(model: torch.nn.Module) -> str:
    """Resolve the penultimate representation hook for timm, SigLIP, and V-JEPA models.

    - Standard timm classifiers (ResNet, ConvNeXt, ViT, DeiT3, FocalNet, Swin): '<clf>:in'
    - Headless timm encoders like SigLIP (get_classifier() is Identity): 'head:out'
    - V-JEPA encoders (no get_classifier(), norms_block.3 is last leaf): 'norms_block.3:out'
    """
    if hasattr(model, "get_classifier"):
        clf = model.get_classifier()
        if clf is not None and not isinstance(clf, torch.nn.Identity):
            for name, mod in model.named_modules():
                if mod is clf and name:
                    return f"{name}:in"

    named_leaves = [
        name for name, mod in model.named_modules() if name and not list(mod.children())
    ]
    if not named_leaves:
        raise RuntimeError("Could not determine penultimate layer for model.")
    return f"{named_leaves[-1]}:out"



class FeatureDecoder(pl.LightningModule):
    def __init__(
        self,
        net: nn.Module,
        target_dim: int,
        target_key: str,
        loss: Literal['mse', 'cross_entropy'] | Callable,
        decode_from: list[str] | None = None,
        finetune_model: bool = False,
        lr: float = 1e-4,
        weight_decay: float = 0.1,
        token_pool: Literal['flatten', 'mean', 'attentive'] = 'flatten',
        pool_num_heads: int = 8,
    ) -> None:
        super().__init__()

        if loss == 'mse':
            loss = nn.MSELoss()
        elif loss == 'cross_entropy':
            loss = nn.BCEWithLogitsLoss() if target_dim == 1 else nn.CrossEntropyLoss()

        self.decode_from = decode_from if decode_from is not None else ["Linear", "Conv2d"]
        self.net = net
        self.target_dim = target_dim
        self.target_key = target_key
        self.finetune_model = finetune_model
        self.lr = lr
        self.weight_decay = weight_decay
        self.token_pool = token_pool
        self.pool_num_heads = pool_num_heads
        self.loss = loss
        self._hooks = []
        self._decoders = nn.ModuleDict()
        self._extracted_features = {}
        self._pending_optimizer_state = None
        self._register_hooks()
        self._init_decoders()
        if not self.finetune_model:
            self.net.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if not self.finetune_model:
            self.net.eval()
        return self

    def forward(self, x):
        self._extracted_features.clear()
        if not self.finetune_model:
            with torch.no_grad():
                self.net(x)
        else:
            self.net(x)

        decoder_preds = {}
        for k, v in self._extracted_features.items():
            if len(v.shape) > 2 and self.token_pool == 'flatten':
                v = v.flatten(1)
            safe_k = sanitize_key_for_module_dict(k)
            decoder_preds[k] = self._decoders[safe_k](v)

        self._extracted_features.clear()
        return decoder_preds

    def _step(self, batch, stage):  # type: ignore
        x, y = batch['Image'], batch[self.target_key]
        y = self._format_input(y)
        decoder_preds = self.forward(x)

        total_loss, decoder_losses = 0.0, {}
        for k, v in decoder_preds.items():
            decoder_losses[f'{stage}-loss/layer {k}'] = self.loss(v, y)
            total_loss += decoder_losses[f'{stage}-loss/layer {k}']

        self.log_dict(
            decoder_losses,
            prog_bar=True,
            on_step=stage == 'train',
            on_epoch=stage != 'train',
        )

        return total_loss, decoder_losses, decoder_preds

    def training_step(self, batch):
        return self._step(batch, 'train')[0]

    def validation_step(self, batch):
        total_loss, _, predictions = self._step(batch, 'val')

        device = next(iter(predictions.values())).device
        if isinstance(self.loss, nn.BCEWithLogitsLoss):
            metric = Accuracy(task='binary').to(device=device)
            name = 'acc'
        elif isinstance(self.loss, nn.CrossEntropyLoss):
            metric = Accuracy(task='multiclass', num_classes=self.target_dim).to(device=device)
            name = 'acc'
        else:
            metric = R2Score().to(device=device)
            name = 'r2'

        decoder_acc = {}
        for k, v in predictions.items():
            decoder_acc[f'val-{name}/layer {k}'] = metric(
                v, self._format_input(batch[self.target_key])
            )

        self.log_dict(
            decoder_acc,
            prog_bar=True,
            on_step=False,
            on_epoch=True,
        )

        return total_loss

    def configure_optimizers(self):
        parameters = list(self._decoders.parameters())
        if self.finetune_model:
            parameters = parameters + list(self.net.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)
        if self._pending_optimizer_state is not None:
            optimizer.load_state_dict(self._pending_optimizer_state)
            self._pending_optimizer_state = None
        return optimizer

    def load_head_checkpoint(self, ckpt: dict, load_optimizer: bool = False) -> None:
        """Restore only the decoder head weights (and optionally optimizer state) from a checkpoint dict."""
        self._decoders.load_state_dict(ckpt["decoders_state_dict"])
        if load_optimizer and ckpt.get("optimizer_state_dict") is not None:
            self._pending_optimizer_state = ckpt["optimizer_state_dict"]

    def _format_input(self, target):
        if isinstance(self.loss, nn.CrossEntropyLoss):
            return target.view(-1).to(dtype=torch.long)
        if len(target.shape) == 1:
            target = target[..., None]
        if isinstance(self.loss, nn.BCEWithLogitsLoss):
            target = target.to(dtype=torch.float32)
        return target

    def _init_decoders(self):
        input_size = self.net.pretrained_cfg['input_size']  # type: ignore
        sample_input = torch.randn(input_size)[None]  # type: ignore
        was_training = self.net.training
        self.net.eval().cpu()
        with torch.no_grad():
            self.net(sample_input)
        if was_training and self.finetune_model:
            self.net.train()

        for k, v in self._extracted_features.items():
            layers: list[nn.Module] = []
            if len(v.shape) > 2:
                if self.token_pool == 'attentive':
                    embed_dim = v.shape[1] if v.ndim == 4 else v.shape[-1]
                    layers.append(
                        AttentivePooler(embed_dim=embed_dim, num_heads=self.pool_num_heads)
                    )
                    feature_shape = embed_dim
                elif self.token_pool == 'mean':
                    layers.append(MeanTokenPooler())
                    feature_shape = v.shape[1] if v.ndim == 4 else v.shape[-1]
                else:
                    feature_shape = v.numel()
            else:
                feature_shape = v.shape[-1]

            layers.extend(
                [
                    nn.BatchNorm1d(feature_shape),
                    nn.Linear(feature_shape, 64),
                    nn.ELU(),
                    nn.Linear(64, self.target_dim),
                ]
            )

            safe_k = sanitize_key_for_module_dict(k)
            self._decoders.add_module(safe_k, nn.Sequential(*layers))

        self._extracted_features.clear()

    def remove_hooks(self):
        for h in self._hooks:
            h.remove()
        self._hooks.clear()

    def _register_hooks(self):
        targets = resolve_layer_targets(self.net, self.decode_from)
        for name, layer, stream in targets:
            self._hooks.append(layer.register_forward_hook(self._make_hook(name, stream)))

    def _make_hook(self, name: str, stream: str):
        def hook(_module, args, output):
            val = extract_stream_tensor(args, output, stream, layer_name=name)
            self._extracted_features[name] = (val.detach() if not self.finetune_model else val)
        return hook


def _to_cpu(obj):
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu()
    if isinstance(obj, dict):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    return obj


def _atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


class HeadOnlyCheckpoint(pl.Callback):
    """Saves only FeatureDecoder._decoders weights (never self.net) on rank 0."""

    def __init__(
        self,
        save_dir: str | Path,
        model_name: str,
        class_names: list[str],
        step_offset: int = 0,
        best_val_loss: float = float("inf"),
        save_every_n_steps: int | None = None,
    ) -> None:
        super().__init__()
        self.save_dir = Path(save_dir)
        self.model_name = model_name
        self.class_names = list(class_names)
        self.step_offset = int(step_offset)
        self.best_val_loss = float(best_val_loss)
        self.save_every_n_steps = save_every_n_steps
        self.best_path = self.save_dir / "decoder_head_best.pt"
        self.last_path = self.save_dir / "decoder_head_last.pt"

    def _mean_metric(self, trainer: pl.Trainer, prefix: str) -> float | None:
        vals = [
            float(v.item() if isinstance(v, torch.Tensor) else v)
            for k, v in trainer.callback_metrics.items()
            if k.startswith(prefix)
        ]
        return sum(vals) / len(vals) if vals else None

    def _payload(
        self, trainer: pl.Trainer, pl_module: FeatureDecoder, include_opt: bool
    ) -> dict:
        opt_state = (
            _to_cpu(trainer.optimizers[0].state_dict())
            if include_opt and trainer.optimizers
            else None
        )
        return {
            "model_name": self.model_name,
            "decode_from": list(pl_module.decode_from),
            "token_pool": pl_module.token_pool,
            "pool_num_heads": pl_module.pool_num_heads,
            "class_names": self.class_names,
            "global_step": int(self.step_offset + trainer.global_step),
            "val_loss": self._mean_metric(trainer, "val-loss/"),
            "val_acc": self._mean_metric(trainer, "val-acc/"),
            "decoders_state_dict": _to_cpu(pl_module._decoders.state_dict()),
            "optimizer_state_dict": opt_state,
        }

    def on_validation_end(self, trainer: pl.Trainer, pl_module: FeatureDecoder) -> None:
        if trainer.sanity_checking or not trainer.is_global_zero:
            return
        last = self._payload(trainer, pl_module, include_opt=True)
        _atomic_save(last, self.last_path)
        if last["val_loss"] is not None and last["val_loss"] < self.best_val_loss:
            self.best_val_loss = last["val_loss"]
            _atomic_save(self._payload(trainer, pl_module, include_opt=False), self.best_path)
            _logger.info(
                f"[{self.model_name}] New best head (step={last['global_step']}, "
                f"val_loss={last['val_loss']:.4f}) -> <{self.best_path}>"
            )

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:
        if (
            self.save_every_n_steps
            and trainer.is_global_zero
            and trainer.global_step > 0
            and trainer.global_step % self.save_every_n_steps == 0
        ):
            _atomic_save(self._payload(trainer, pl_module, include_opt=True), self.last_path)

    def on_fit_end(self, trainer: pl.Trainer, pl_module: FeatureDecoder) -> None:
        if trainer.is_global_zero:
            _atomic_save(self._payload(trainer, pl_module, include_opt=True), self.last_path)
