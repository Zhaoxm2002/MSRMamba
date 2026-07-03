from typing import List

import numpy as np
import pytorch_lightning as pl
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

try:
    from mamba_ssm import Mamba

    MAMBA_AVAILABLE = True
except ImportError:
    MAMBA_AVAILABLE = False

    class Mamba(nn.Module):
        def __init__(self, *args, **kwargs):
            super().__init__()
            raise RuntimeError(
                "mamba-ssm is not installed. Install it with: "
                "pip install mamba-ssm causal-conv1d"
            )


def vector_cross_entropy(y_pred, y_true, eps=1e-5):
    h = y_true * torch.log(y_pred + eps)
    if y_pred.ndim == 3:
        h = h.mean(-1).sum(-1)
    else:
        h = h.sum(-1)
    return -h.mean()


def channel_shuffle(x, groups=4):
    batch_size, seq_len, dim = x.shape
    if dim % groups != 0:
        return x
    x = x.view(batch_size, seq_len, groups, dim // groups)
    x = x.transpose(2, 3).contiguous()
    return x.view(batch_size, seq_len, dim)


class LightweightMambaBlock(nn.Module):
    def __init__(self, d_model, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        if not MAMBA_AVAILABLE:
            raise RuntimeError(
                "mamba-ssm is not installed. Install it with: "
                "pip install mamba-ssm causal-conv1d"
            )

        bottleneck_dim = max(d_model // 4, 16)
        self.norm = nn.LayerNorm(d_model)
        self.proj_down = nn.Linear(d_model, bottleneck_dim)
        self.mamba = Mamba(
            d_model=bottleneck_dim,
            d_state=8,
            d_conv=d_conv,
            expand=1,
        )
        self.proj_up = nn.Linear(bottleneck_dim, d_model)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x):
        residual = x
        x = self.norm(x)
        x = self.proj_down(x)
        x = self.act(x)
        x = self.mamba(x)
        x = self.proj_up(x)
        x = self.dropout(x)
        x = residual + x

        x = channel_shuffle(x)
        residual = x
        x = self.norm2(x)
        x = self.ffn(x)
        return residual + x


class PatchMambaBlock(nn.Module):
    def __init__(self, d_model, patch_size, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.patch_size = patch_size
        self.patch_pos_embed = nn.Parameter(torch.randn(1, 1, patch_size, d_model) * 0.02)
        self.pool_weight = nn.Linear(d_model, 1)
        self.patch_embed = nn.Linear(d_model, d_model)
        self.mamba = LightweightMambaBlock(d_model, d_state, d_conv, expand, dropout)
        self.patch_reconstruct = nn.Linear(d_model, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        batch_size, seq_len, dim = x.shape
        patch_size = self.patch_size
        num_patches = seq_len // patch_size

        x_trunc = x[:, : num_patches * patch_size, :]
        patches = x_trunc.reshape(batch_size, num_patches, patch_size, dim)

        if patch_size <= self.patch_pos_embed.shape[2]:
            patches = patches + self.patch_pos_embed[:, :, :patch_size, :]
        else:
            pos = F.interpolate(
                self.patch_pos_embed.squeeze(0).transpose(1, 2),
                size=patch_size,
                mode="linear",
                align_corners=False,
            ).transpose(1, 2).unsqueeze(0)
            patches = patches + pos

        pool_weights = F.softmax(self.pool_weight(patches), dim=2)
        patch_repr = (patches * pool_weights).sum(dim=2)
        patch_repr = self.patch_embed(patch_repr)

        patch_out = self.mamba(patch_repr)
        patch_out = self.patch_reconstruct(patch_out)
        patch_out = patch_out.unsqueeze(2).expand(-1, -1, patch_size, -1)
        out = patch_out.reshape(batch_size, num_patches * patch_size, dim)

        if seq_len > num_patches * patch_size:
            out = torch.cat([out, x[:, num_patches * patch_size :, :]], dim=1)

        return self.norm(x + out)


class MultiScaleRouterFFT(nn.Module):
    def __init__(self, d_model, num_patch_sizes, top_k=2, num_freq=8):
        super().__init__()
        self.top_k = top_k
        self.num_freq = num_freq
        self.freq_proj = nn.Linear(d_model, d_model)
        self.merge = nn.Linear(d_model * 2, d_model)
        self.route_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Linear(d_model, num_patch_sizes),
        )
        self.noise_linear = nn.Linear(d_model, num_patch_sizes)

    def forward(self, x):
        x_time = x.mean(dim=1)
        x_freq = torch.fft.rfft(x.transpose(1, 2), dim=-1)
        amplitudes = torch.abs(x_freq)

        k = min(self.num_freq, amplitudes.shape[-1])
        top_amp, _ = torch.topk(amplitudes, k, dim=-1)
        freq_features = self.freq_proj(top_amp.mean(dim=-1))

        fused = self.merge(torch.cat([x_time, freq_features], dim=-1))
        logits = self.route_mlp(fused)

        if self.training:
            noise = torch.randn_like(logits) * F.softplus(self.noise_linear(fused))
            logits = logits + noise * 0.1

        weights = F.softmax(logits, dim=-1)
        top_k_weights, top_k_indices = torch.topk(weights, self.top_k, dim=-1)
        top_k_weights = top_k_weights / (top_k_weights.sum(dim=-1, keepdim=True) + 1e-8)
        return weights, top_k_weights, top_k_indices


class AdaptiveMultiScaleMambaBlock(nn.Module):
    def __init__(
        self,
        d_model,
        patch_sizes,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
        top_k=2,
        num_freq=8,
        use_checkpoint=False,
        memory_efficient=False,
    ):
        super().__init__()
        self.num_scales = len(patch_sizes)
        self.top_k = top_k
        self.use_checkpoint = use_checkpoint
        self.memory_efficient = memory_efficient
        self.mamba_blocks = nn.ModuleList(
            [PatchMambaBlock(d_model, ps, d_state, d_conv, expand, dropout) for ps in patch_sizes]
        )
        self.router = MultiScaleRouterFFT(d_model, self.num_scales, top_k=top_k, num_freq=num_freq)

    def _forward_scale(self, scale_idx, x):
        return self.mamba_blocks[scale_idx](x)

    def forward(self, x):
        batch_size, seq_len, dim = x.shape
        _, top_k_weights, top_k_indices = self.router(x)

        if self.memory_efficient:
            output = torch.zeros_like(x)
            for b in range(batch_size):
                sample_out = torch.zeros(seq_len, dim, device=x.device, dtype=x.dtype)
                for k_idx in range(self.top_k):
                    scale_idx = top_k_indices[b, k_idx].item()
                    weight = top_k_weights[b, k_idx]
                    x_b = x[b : b + 1]
                    if self.use_checkpoint and self.training:
                        out = checkpoint(self._forward_scale, scale_idx, x_b, use_reentrant=False)
                    else:
                        out = self.mamba_blocks[scale_idx](x_b)
                    sample_out = sample_out + weight * out.squeeze(0)
                output[b] = sample_out
            return output

        selected_scales = top_k_indices.unique().tolist()
        scale_outputs_dict = {}
        for i in selected_scales:
            if self.use_checkpoint and self.training:
                out_i = checkpoint(self._forward_scale, i, x, use_reentrant=False)
            else:
                out_i = self.mamba_blocks[i](x)
            scale_outputs_dict[i] = out_i

        scale_outputs = [
            scale_outputs_dict[i] if i in scale_outputs_dict else torch.zeros_like(x)
            for i in range(self.num_scales)
        ]
        scale_outputs = torch.stack(scale_outputs, dim=1)
        weight_mask = torch.zeros(batch_size, self.num_scales, device=x.device)
        weight_mask.scatter_(1, top_k_indices, top_k_weights)
        weight_mask = weight_mask.unsqueeze(-1).unsqueeze(-1)
        return (scale_outputs * weight_mask).sum(dim=1)


class MSRMambaEncoder(nn.Module):
    def __init__(
        self,
        d_model,
        num_layers,
        patch_sizes,
        d_state=16,
        d_conv=4,
        expand=2,
        dropout=0.1,
        top_k=2,
        num_freq=8,
        use_checkpoint=False,
        memory_efficient=False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.layers = nn.ModuleList(
            [
                AdaptiveMultiScaleMambaBlock(
                    d_model,
                    patch_sizes,
                    d_state,
                    d_conv,
                    expand,
                    dropout,
                    top_k,
                    num_freq,
                    use_checkpoint,
                    memory_efficient,
                )
                for _ in range(num_layers)
            ]
        )

    def forward(self, x):
        for layer in self.layers:
            if self.use_checkpoint and self.training:
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                x = layer(x)
        return x


class MSRMamba(pl.LightningModule):
    def __init__(
        self,
        lr: float = 1e-3,
        in_channels: int = 3,
        in_samples: int = 3001,
        d_model: int = 32,
        num_layers: int = 3,
        patch_sizes: List[int] = None,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
        dropout: float = 0.1,
        top_k: int = 2,
        num_freq: int = 8,
        use_checkpoint: bool = False,
        memory_efficient: bool = False,
    ):
        super().__init__()
        self.save_hyperparameters()
        if patch_sizes is None:
            patch_sizes = [6, 12, 24, 48]

        self.lr = lr
        self.in_samples = in_samples
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels, d_model, kernel_size=7, stride=2, padding=3),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )

        stem_len = (in_samples + 1) // 2
        self.instance_norm = nn.InstanceNorm1d(d_model, affine=True)
        self.pos_embed = nn.Parameter(torch.randn(1, stem_len, d_model) * 0.02)
        self.encoder = MSRMambaEncoder(
            d_model=d_model,
            num_layers=num_layers,
            patch_sizes=patch_sizes,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            dropout=dropout,
            top_k=top_k,
            num_freq=num_freq,
            use_checkpoint=use_checkpoint,
            memory_efficient=memory_efficient,
        )
        self.decoder = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_model * 2, d_model),
            nn.GELU(),
        )
        self.upsample = nn.ConvTranspose1d(
            d_model, d_model // 2, kernel_size=4, stride=2, padding=1
        )
        self.decoder_conv = nn.Sequential(
            nn.Conv1d(d_model // 2, d_model // 2, kernel_size=3, padding=1),
            nn.BatchNorm1d(d_model // 2),
            nn.GELU(),
            nn.Conv1d(d_model // 2, 3, kernel_size=1),
        )

    def forward(self, x):
        h = self.stem(x)
        h = self.instance_norm(h)
        h = h.transpose(1, 2)

        if h.shape[1] <= self.pos_embed.shape[1]:
            h = h + self.pos_embed[:, : h.shape[1], :]
        else:
            pos = F.interpolate(
                self.pos_embed.transpose(1, 2),
                size=h.shape[1],
                mode="linear",
                align_corners=False,
            ).transpose(1, 2)
            h = h + pos

        h = self.encoder(h)
        h = self.decoder(h)
        h = h.transpose(1, 2)
        h = self.upsample(h)
        h = self.decoder_conv(h)

        if h.shape[2] != self.in_samples:
            h = F.interpolate(h, size=self.in_samples, mode="linear", align_corners=False)

        return torch.softmax(h, dim=1)

    def shared_step(self, batch):
        x = batch["X"]
        y_true = batch["y"]
        y_pred = self(x)
        return vector_cross_entropy(y_pred, y_true)

    def training_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        self.log("train_loss", loss, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.shared_step(batch)
        self.log("val_loss", loss, prog_bar=True)
        return loss

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(self.parameters(), lr=self.lr, weight_decay=0.01)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=5
        )
        return {
            "optimizer": optimizer,
            "lr_scheduler": {"scheduler": scheduler, "monitor": "val_loss"},
        }

    def predict_step(self, batch, batch_idx=None, dataloader_idx=None):
        x = batch["X"]
        pred = self(x)
        p_sample = torch.argmax(pred[:, 0, :], dim=-1)
        s_sample = torch.argmax(pred[:, 1, :], dim=-1)
        return pred, p_sample, s_sample


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


__all__ = ["MSRMamba", "count_parameters", "vector_cross_entropy"]
