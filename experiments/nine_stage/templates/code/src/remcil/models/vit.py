"""Plain ViT-style shared encoder.

This is a semantic reimplementation of a plain pre-norm ViT block stack. It is
**not** a copy of MedCoSS's custom ``TransformerEncoderLayer`` / Uni-Perceiver
code, and contains no deep prompt, layer scale, drop-path, adapters, or other
non-plain additions.
"""

from __future__ import annotations

import torch
from torch import nn

from remcil.models.config import EncoderConfig


class Mlp(nn.Module):
    def __init__(self, config: EncoderConfig):
        super().__init__()
        hidden = int(config.embed_dim * config.mlp_ratio)
        self.fc1 = nn.Linear(config.embed_dim, hidden)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(config.dropout)
        self.fc2 = nn.Linear(hidden, config.embed_dim)
        self.drop2 = nn.Dropout(config.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.drop1(x)
        x = self.fc2(x)
        x = self.drop2(x)
        return x


class ViTBlock(nn.Module):
    """Standard pre-norm ViT block: ``x + MHA(LN(x))`` then ``x + MLP(LN(x))``."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.norm1 = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.attn = nn.MultiheadAttention(
            config.embed_dim,
            config.num_heads,
            dropout=config.attention_dropout,
            batch_first=True,
        )
        self.norm2 = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        self.mlp = Mlp(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = (
            x
            + self.attn(
                self.norm1(x), self.norm1(x), self.norm1(x), need_weights=False
            )[0]
        )
        x = x + self.mlp(self.norm2(x))
        return x


class PlainViTBackbone(nn.Module):
    """Shared plain ViT-style encoder returning the shared CLS embedding."""

    def __init__(self, config: EncoderConfig):
        super().__init__()
        self.config = config
        self.cls_token = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.cls_pos_embed = nn.Parameter(torch.zeros(1, 1, config.embed_dim))
        self.blocks = nn.ModuleList([ViTBlock(config) for _ in range(config.depth)])
        self.norm = nn.LayerNorm(config.embed_dim, eps=config.layer_norm_eps)
        nn.init.normal_(self.cls_token, std=0.02)
        nn.init.normal_(self.cls_pos_embed, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        # tokens: [B, N, D] — dimension-specific patch tokens (already
        # position-embedded by the tokenizer). This backbone prepends its shared
        # CLS token and runs the same shared transformer stack.
        batch = tokens.shape[0]
        cls_tokens = self.cls_token.expand(batch, -1, -1) + self.cls_pos_embed
        x = torch.cat([cls_tokens, tokens], dim=1)  # [B, 1 + N, D]
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, 0]  # [B, D] shared CLS embedding
