"""Masked binary cross-entropy (with logits).

A pure, tensor-level loss. It does not receive a stage, task id, dataset name,
or manifest — only logits, targets, and a validity mask.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_bce_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_label_mask: torch.Tensor,
) -> torch.Tensor:
    """Elementwise BCEWithLogits masked and normalized by the valid-label count.

    ``L = sum_ic m_ic * BCEWithLogits(z_ic, y_ic) / sum_ic m_ic``.

    The denominator is the number of valid labels, not the batch size, class
    count, or total element count. A supplied tensor with zero valid labels
    fails fast rather than silently returning 0.

    ``valid_label_mask`` must be ``torch.bool``. ``logits``, ``targets``, and
    ``valid_label_mask`` must share the same shape; ``targets`` must be a
    floating tensor with values in ``[0, 1]``.
    """
    if logits.shape != targets.shape or logits.shape != valid_label_mask.shape:
        raise ValueError(
            "shape mismatch: "
            f"logits {tuple(logits.shape)}, targets {tuple(targets.shape)}, "
            f"mask {tuple(valid_label_mask.shape)}"
        )
    if valid_label_mask.dtype != torch.bool:
        raise TypeError(
            f"valid_label_mask must be torch.bool, got {valid_label_mask.dtype}"
        )
    if not torch.is_floating_point(logits):
        raise TypeError("logits must be a floating-point tensor")
    if not torch.is_floating_point(targets):
        raise TypeError("targets must be a floating-point tensor")
    if not torch.all((targets >= 0.0) & (targets <= 1.0)):
        raise ValueError("targets must be in [0, 1]")

    num_valid = valid_label_mask.sum()
    if num_valid.item() == 0:
        raise ValueError(
            "masked_bce received no valid labels (valid_label_mask.sum() == 0)"
        )

    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    mask_float = valid_label_mask.to(dtype=bce.dtype)
    return (bce * mask_float).sum() / num_valid
