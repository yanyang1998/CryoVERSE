"""CryoVERSE inference-only model definitions.

The parameter layout intentionally follows the training implementation so that
released safetensors checkpoints can be loaded without conversion.
"""

from __future__ import annotations

import math
from functools import partial

import torch
from timm.layers import RotaryEmbeddingCat, apply_rot_embed_cat
from timm.models.vision_transformer import Attention, Block, VisionTransformer
from torch import nn


class BatchNormTokens(nn.SyncBatchNorm):
    """Batch normalization for tensors shaped ``[batch, tokens, channels]``."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        x = x.reshape(batch * tokens, channels)
        x = super().forward(x)
        return x.reshape(batch, tokens, channels)


class RotaryAttention(Attention):
    """ViT attention with two-dimensional rotary position embeddings."""

    def __init__(self, dim: int, num_heads: int = 8, **kwargs) -> None:
        super().__init__(dim=dim, num_heads=num_heads, **kwargs)
        self.rope = RotaryEmbeddingCat(dim // num_heads, in_pixels=False)
        self.grid_size: tuple[int, int] | None = None
        self.num_prefix_tokens = 1
        self.num_register_tokens = 0

    def _position_embedding(self, tokens: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        if self.grid_size is None:
            patch_tokens = tokens - self.num_prefix_tokens - self.num_register_tokens
            side = math.isqrt(patch_tokens)
            if side * side != patch_tokens:
                raise ValueError("Cannot infer a square patch grid from {} tokens".format(tokens))
            grid_size = (side, side)
        else:
            grid_size = self.grid_size

        spatial = self.rope.get_embed(list(grid_size)).to(device=device, dtype=dtype)
        expected = tokens - self.num_prefix_tokens - self.num_register_tokens
        if spatial.shape[0] != expected:
            raise ValueError(
                "RoPE grid {} contains {} positions, but the input has {} patch tokens".format(
                    grid_size, spatial.shape[0], expected
                )
            )

        # RotaryEmbeddingCat stores sin in the first half and cos in the second.
        # Prefix/register tokens use the identity rotation (sin=0, cos=1).
        identity = torch.zeros(
            self.num_prefix_tokens + self.num_register_tokens,
            spatial.shape[-1],
            device=device,
            dtype=dtype,
        )
        identity[:, spatial.shape[-1] // 2 :] = 1
        return torch.cat(
            [identity[: self.num_prefix_tokens], spatial, identity[self.num_prefix_tokens :]], dim=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, tokens, channels = x.shape
        qkv = self.qkv(x).reshape(
            batch, tokens, 3, self.num_heads, channels // self.num_heads
        ).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        position = self._position_embedding(tokens, x.device, q.dtype)
        q = apply_rot_embed_cat(q, position)
        k = apply_rot_embed_cat(k, position)
        attention = (q @ k.transpose(-2, -1)) * self.scale
        attention = self.attn_drop(attention.softmax(dim=-1))
        x = (attention @ v).transpose(1, 2).reshape(batch, tokens, channels)
        return self.proj_drop(self.proj(x))


class RotaryBlock(Block):
    """A timm transformer block using :class:`RotaryAttention`."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        dim = kwargs.get("dim", args[0] if args else 768)
        self.attn = RotaryAttention(
            dim=dim,
            num_heads=kwargs.get("num_heads", 8),
            qkv_bias=kwargs.get("qkv_bias", False),
            qk_norm=kwargs.get("qk_norm", False),
            attn_drop=kwargs.get("attn_drop", 0.0),
            proj_drop=kwargs.get("proj_drop", 0.0),
            norm_layer=kwargs.get("norm_layer", nn.LayerNorm),
        )


class CryoVerseEncoder(VisionTransformer):
    """Single-channel ViT-B/14 used by CryoVERSE.

    The class token is the 768-dimensional global representation. Patch tokens
    form the dense representation used by the particle picker.
    """

    patch_size = 14
    feature_dim = 768
    num_register_tokens = 4

    def __init__(self, use_batch_norm: bool = True) -> None:
        super().__init__(
            img_size=224,
            patch_size=self.patch_size,
            in_chans=1,
            num_classes=0,
            embed_dim=self.feature_dim,
            depth=12,
            num_heads=12,
            mlp_ratio=4,
            qkv_bias=True,
            norm_layer=partial(nn.LayerNorm, eps=1e-6),
            block_fn=RotaryBlock,
            dynamic_img_size=True,
        )
        self.pos_embed.requires_grad_(False)
        nn.init.zeros_(self.pos_embed)
        self.register_tokens = nn.Parameter(
            torch.empty(1, self.num_register_tokens, self.feature_dim)
        )
        nn.init.normal_(self.register_tokens, std=1e-6)
        if use_batch_norm:
            for block in self.blocks:
                block.norm2 = BatchNormTokens(self.feature_dim)
        self.head = nn.Identity()

        for block in self.blocks:
            block.attn.num_register_tokens = self.num_register_tokens

    def forward_tokens(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 1:
            raise ValueError("Expected input shape [batch, 1, height, width]")
        if x.shape[-2] % self.patch_size or x.shape[-1] % self.patch_size:
            raise ValueError("Input height and width must be divisible by 14")

        grid_size = (x.shape[-2] // self.patch_size, x.shape[-1] // self.patch_size)
        for block in self.blocks:
            block.attn.grid_size = grid_size

        x = self.patch_embed(x)
        x = self._pos_embed(x)
        registers = self.register_tokens.expand(x.shape[0], -1, -1)
        x = torch.cat([x, registers], dim=1)
        x = self.norm_pre(self.patch_drop(x))
        x = self.blocks(x)
        return self.norm(x)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.forward_tokens(x)[:, 0]

    def patch_tokens(self, x: torch.Tensor) -> torch.Tensor:
        tokens = self.forward_tokens(x)
        return tokens[:, 1 : -self.num_register_tokens]


class QualityRanker(nn.Module):
    """CryoRanker-VERSE scalar quality predictor."""

    def __init__(self, encoder: CryoVerseEncoder | None = None) -> None:
        super().__init__()
        self.backbone = encoder or CryoVerseEncoder()
        self.head = nn.Linear(self.backbone.feature_dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.head(self.backbone(x))).squeeze(-1)


class DensePickerHead(nn.Module):
    """Lightweight CenterNet-style head described in the CryoVERSE paper."""

    def __init__(self, in_channels: int = 768, hidden_channels: int = 256) -> None:
        super().__init__()
        self.feat_adapter = nn.Sequential(
            nn.Conv2d(in_channels, hidden_channels, 3, padding=1),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
        )
        self.heatmap = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 1, 1),
        )
        self.offset = nn.Sequential(
            nn.Conv2d(hidden_channels, hidden_channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, 2, 1),
        )

    def forward(self, tokens: torch.Tensor, grid_size: tuple[int, int]) -> tuple[torch.Tensor, torch.Tensor]:
        batch, count, channels = tokens.shape
        height, width = grid_size
        if count != height * width:
            raise ValueError("Patch-token count does not match the requested grid")
        features = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        features = self.feat_adapter(features)
        return self.heatmap(features), self.offset(features)


class ParticlePicker(nn.Module):
    """CryoVERSE encoder with the dense particle-center prediction head."""

    input_size = 672

    def __init__(self, encoder: CryoVerseEncoder | None = None) -> None:
        super().__init__()
        self.backbone = encoder or CryoVerseEncoder()
        self.det_head = DensePickerHead(self.backbone.feature_dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        tokens = self.backbone.patch_tokens(x)
        grid = (x.shape[-2] // self.backbone.patch_size, x.shape[-1] // self.backbone.patch_size)
        return self.det_head(tokens, grid)
