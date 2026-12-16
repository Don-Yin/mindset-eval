import logging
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
        return torch.optim.AdamW(parameters, lr=self.lr, weight_decay=self.weight_decay)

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
