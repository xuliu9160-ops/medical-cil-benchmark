"""Unified RE-MCIL model: two tokenizers, one shared ViT, one cumulative head."""

from __future__ import annotations

import torch
from torch import nn

from remcil.models.config import ModelConfig
from remcil.models.head import ExpandableMultiLabelHead
from remcil.models.tokenizers import PatchTokenizer2D, PatchTokenizer3D
from remcil.models.vit import PlainViTBackbone


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


class REMCILModel(nn.Module):
    """Two dimension-specific tokenizers feeding one shared backbone + one head.

    Tokenizer choice is driven solely by input tensor dimensionality
    (``ndim == 4`` -> 2D, ``ndim == 5`` -> 3D). No task/stage/dataset identity
    reaches ``forward``.
    """

    def __init__(self, config: ModelConfig, num_classes: int):
        super().__init__()
        self.config = config
        self.tokenizer_2d = PatchTokenizer2D(config.tokenizer_2d)
        self.tokenizer_3d = PatchTokenizer3D(config.tokenizer_3d)
        self.backbone = PlainViTBackbone(config.encoder)
        self.head = ExpandableMultiLabelHead(
            config.encoder.embed_dim,
            num_classes,
            head_init_seed=config.head_init_seed,
        )

    def _route(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim == 4:
            return self.tokenizer_2d(x)
        if x.ndim == 5:
            return self.tokenizer_3d(x)
        raise ValueError(
            f"expected 4D (2D image) or 5D (3D volume) input, got ndim={x.ndim}"
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Return the shared CLS embedding ``[B, embed_dim]``."""
        tokens = self._route(x)
        return self.backbone(tokens)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw cumulative-head logits ``[B, current_num_classes]``."""
        features = self.forward_features(x)
        return self.head(features)

    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Independent per-class sigmoid probabilities (not used for training)."""
        return torch.sigmoid(self.forward(x))

    def expand_head(self, new_num_classes: int) -> "REMCILModel":
        self.head.expand(new_num_classes)
        return self

    def parameter_counts(self):
        return {
            "tokenizer_2d": count_parameters(self.tokenizer_2d),
            "tokenizer_3d": count_parameters(self.tokenizer_3d),
            "backbone": count_parameters(self.backbone),
            "head": count_parameters(self.head),
            "total": count_parameters(self),
        }
