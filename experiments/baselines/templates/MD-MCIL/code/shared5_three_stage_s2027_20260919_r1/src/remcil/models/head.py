"""Cumulative multi-label classifier head with deterministic expansion.

The head is a single ``nn.Linear(embed_dim, current_num_classes)`` producing raw
independent class logits. Expansion is append-only: old rows are preserved
exactly, and new rows are initialized deterministically from ``head_init_seed``
and the global row index, independent of the global torch RNG state.
"""

from __future__ import annotations

import torch
from torch import nn

_INIT_STD = 0.02
_SEED_STRIDE = 1_000_003


class ExpandableMultiLabelHead(nn.Module):
    def __init__(self, embed_dim: int, num_classes: int, head_init_seed: int = 0):
        super().__init__()
        if embed_dim <= 0:
            raise ValueError(f"embed_dim must be > 0, got {embed_dim}")
        if num_classes <= 0:
            raise ValueError(f"num_classes must be > 0, got {num_classes}")
        self.embed_dim = embed_dim
        self.head_init_seed = head_init_seed
        self.linear = nn.Linear(embed_dim, num_classes)
        self._init_rows(range(num_classes))

    @property
    def num_classes(self) -> int:
        return self.linear.out_features

    def _row_seed(self, row_index: int) -> int:
        return self.head_init_seed * _SEED_STRIDE + row_index

    def _init_row(self, row_index: int):
        generator = torch.Generator()
        generator.manual_seed(self._row_seed(row_index))
        weight = torch.randn(self.embed_dim, generator=generator) * _INIT_STD
        bias = torch.randn((), generator=generator).item() * _INIT_STD
        return weight, bias

    def _init_rows(self, row_indices) -> None:
        with torch.no_grad():
            for r in row_indices:
                weight, bias = self._init_row(r)
                self.linear.weight[r].copy_(weight)
                self.linear.bias[r].copy_(bias)

    def expand(self, new_num_classes: int) -> "ExpandableMultiLabelHead":
        """Grow the head to ``new_num_classes`` (append-only, deterministic).

        The replacement ``Linear`` is created on the *same device and dtype* as
        the current one, so expansion never silently downgrades dtype (e.g.
        ``float64`` -> ``float32``) or drops the head off the model's device
        (e.g. ``mps`` -> ``cpu``).
        """
        old = self.linear.out_features
        if new_num_classes < old:
            raise ValueError(
                f"cannot shrink head from {old} to {new_num_classes} classes"
            )
        if new_num_classes == old:
            return self

        device = self.linear.weight.device
        with torch.random.fork_rng(devices=[device.index] if device.type == "cuda" else []):
            new_linear = nn.Linear(
                self.embed_dim,
                new_num_classes,
                device=device,
                dtype=self.linear.weight.dtype,
            )
        with torch.no_grad():
            # Preserve old rows exactly (same device/dtype, so bitwise).
            new_linear.weight[:old].copy_(self.linear.weight)
            new_linear.bias[:old].copy_(self.linear.bias)
        self.linear = new_linear
        self._init_rows(range(old, new_num_classes))
        return self

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.linear(features)
