"""Shared AdamW optimizer factory with a fairness parameter-group policy.

The single common optimizer partitions parameters into exactly two groups:

* **body** — 2D tokenizer, 3D tokenizer, shared backbone — uses the configured
  ``weight_decay``.
* **head** — the cumulative classification head — uses ``weight_decay = 0``.

The head must never receive weight decay: at later stages the old head rows may
have no ground-truth gradient, and since old/new rows share one ``Linear``
parameter, decay would cause the old rows to drift artificially even though
their gradient is zero. This is a shared policy for *all* baselines, not a
method-specific hack.
"""

from __future__ import annotations

import torch

from remcil.training.config import OptimizerConfig


def _split_params(model):
    """Return ``(body_params, head_params)`` (``requires_grad`` only, no overlap)."""
    body, head = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if name.startswith("head."):
            head.append(p)
        else:
            body.append(p)
    return body, head


def build_optimizer(model, optimizer_config: OptimizerConfig):
    """Build the shared AdamW optimizer with body/head parameter groups."""
    if optimizer_config.name.lower() != "adamw":
        raise ValueError(f"unsupported optimizer {optimizer_config.name!r}")
    body, head = _split_params(model)
    groups = [
        {"params": body, "weight_decay": optimizer_config.weight_decay},
        {"params": head, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(
        groups,
        lr=optimizer_config.learning_rate,
        betas=tuple(optimizer_config.betas),
        eps=optimizer_config.eps,
    )
