"""Dimension-specific patch tokenizers (2D and 3D).

Each tokenizer owns its own patch projection and its own patch positional
embedding. The two tokenizers are independent parameter objects.
"""

from __future__ import annotations

import torch
from torch import nn

from remcil.models.config import Tokenizer2DConfig, Tokenizer3DConfig


class PatchTokenizer2D(nn.Module):
    """2D patch tokenizer: ``[B, C, H, W] -> [B, N2D, D]``."""

    def __init__(self, config: Tokenizer2DConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Conv2d(
            config.in_channels,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        grid_h = config.image_size[0] // config.patch_size[0]
        grid_w = config.image_size[1] // config.patch_size[1]
        self.num_patches = grid_h * grid_w
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, config.embed_dim)
        )
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4:
            raise ValueError(
                f"2D tokenizer expects [B, C, H, W] (ndim=4), got ndim={x.ndim}"
            )
        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"expected {self.config.in_channels} channels, got {x.shape[1]}"
            )
        expected = (self.config.image_size[0], self.config.image_size[1])
        if tuple(x.shape[2:]) != expected:
            raise ValueError(
                f"expected spatial size {expected}, got {tuple(x.shape[2:])}"
            )
        x = self.proj(x)  # [B, D, h, w]
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]
        return x + self.pos_embed


class PatchTokenizer3D(nn.Module):
    """3D patch tokenizer: ``[B, C, D, H, W] -> [B, N3D, D]``."""

    def __init__(self, config: Tokenizer3DConfig):
        super().__init__()
        self.config = config
        self.proj = nn.Conv3d(
            config.in_channels,
            config.embed_dim,
            kernel_size=config.patch_size,
            stride=config.patch_size,
        )
        grid_d = config.volume_size[0] // config.patch_size[0]
        grid_h = config.volume_size[1] // config.patch_size[1]
        grid_w = config.volume_size[2] // config.patch_size[2]
        self.num_patches = grid_d * grid_h * grid_w
        self.pos_embed = nn.Parameter(
            torch.zeros(1, self.num_patches, config.embed_dim)
        )
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 5:
            raise ValueError(
                f"3D tokenizer expects [B, C, D, H, W] (ndim=5), got ndim={x.ndim}"
            )
        if x.shape[1] != self.config.in_channels:
            raise ValueError(
                f"expected {self.config.in_channels} channels, got {x.shape[1]}"
            )
        expected = tuple(self.config.volume_size)
        if tuple(x.shape[2:]) != expected:
            raise ValueError(
                f"expected volume size {expected}, got {tuple(x.shape[2:])}"
            )
        x = self.proj(x)  # [B, D, d, h, w]
        x = x.flatten(2).transpose(1, 2)  # [B, N, D]
        return x + self.pos_embed
