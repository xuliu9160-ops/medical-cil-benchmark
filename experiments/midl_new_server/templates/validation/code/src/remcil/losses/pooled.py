"""Pooled masked BCE over several same-semantics groups.

A memory draw is grouped by tensor rank, because 2D and 3D records cannot be
stacked into one tensor. Canonical replay-based methods instead concatenate the
replay samples with everything else and take **one** loss over the concatenation
(mammoth's ER does exactly ``self.loss(torch.cat(...), torch.cat(...))``). We
cannot concatenate, so we reproduce the value of that single loss instead:

    masked_bce(concat of groups)
        = sum_g sum_ic m * bce  /  sum_g sum_ic m
        = sum_g ( n_g * L_g )   /  sum_g n_g

where ``n_g`` is group *g*'s valid-label count and ``L_g`` its own masked BCE.
Pooling by valid-label count is therefore not a weighting choice -- it is the
identity that makes a rank-grouped forward numerically equal to the
concatenated one. A test checks the identity against a real concatenation.

Groups with no valid labels contribute nothing and are skipped, so the
underlying loss never sees a zero-valid tensor and keeps its fail-fast. If
*every* group is empty the result is ``None``, which lets a caller add nothing
at all rather than attaching a zero to the graph.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Tuple

import torch

from remcil.losses.masked_bce import masked_bce_with_logits


@dataclass(frozen=True)
class PooledLoss:
    """The pooled loss plus the accounting a report needs."""

    total: Optional[torch.Tensor]
    num_valid_labels: int
    num_groups: int
    num_contributing_groups: int
    per_group: Tuple[Tuple[int, float], ...]  # (num_valid, detached loss)

    @property
    def is_empty(self) -> bool:
        return self.total is None

    @property
    def detached(self) -> Optional[float]:
        return None if self.total is None else float(self.total.detach().item())


def pooled_masked_bce(
    groups: Iterable[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> PooledLoss:
    """Masked BCE over several groups, pooled by valid-label count.

    Each group is ``(logits, target, valid_label_mask)``, already sliced to the
    current head width and already on the model's device.
    """
    groups = list(groups)
    numerator: Optional[torch.Tensor] = None
    total_valid = 0
    per_group: List[Tuple[int, float]] = []
    contributing = 0

    for logits, target, mask in groups:
        num_valid = int(mask.sum().item())
        if num_valid == 0:
            per_group.append((0, 0.0))
            continue
        loss = masked_bce_with_logits(logits, target, mask)
        weighted = loss * float(num_valid)
        numerator = weighted if numerator is None else numerator + weighted
        total_valid += num_valid
        contributing += 1
        per_group.append((num_valid, float(loss.detach().item())))

    total = None if numerator is None else numerator / float(total_valid)
    return PooledLoss(
        total=total,
        num_valid_labels=total_valid,
        num_groups=len(groups),
        num_contributing_groups=contributing,
        per_group=tuple(per_group),
    )
