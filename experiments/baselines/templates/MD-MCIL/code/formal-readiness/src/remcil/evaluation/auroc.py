"""Valid-label-aware per-class AUROC (secondary metric; see D-E5).

AUROC is computed by the rank formulation of the Mann-Whitney U statistic,

    AUROC = (U - n_pos*(n_pos+1)/2) / (n_pos * n_neg),
    U      = sum of the ranks of the positive samples,

with **average ranks assigned to tied scores**, which is the same value
``sklearn.metrics.roc_auc_score`` returns.  The rank form is used rather than
integrating a step-wise ROC curve because it handles ties exactly rather than
by an ordering convention.

Two properties this module holds to, both from the brief:

* Only positions with ``valid_label_mask == True`` are used.  A masked position
  is never treated as a negative (section 3 law 1).
* AUROC needs **both** a positive and a negative to exist.  A class with no
  positives *or* no negatives is reported ``defined=False`` with a reason and is
  never reported as ``0.0`` (section 9.3).  This is a stricter condition than AP's,
  which needs only a positive.

Like AP, AUROC is a ranking metric over raw logits: ``sigmoid`` is monotone, so
it does not change the ranking and the logits are used directly.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass(frozen=True)
class PerClassAUROC:
    """Per-class AUROC result including its support and undefined status."""

    class_index: int
    auroc: float
    num_valid: int
    num_positive: int
    num_negative: int
    defined: bool
    undefined_reason: Optional[str]


def _average_ranks(sorted_scores: torch.Tensor) -> torch.Tensor:
    """Ranks 1..n with tied scores sharing their average rank.

    ``sorted_scores`` must be ascending.  Implemented by walking the boundaries
    of equal-score runs, so the result does not depend on the order in which
    equal scores were fed in.
    """
    n = sorted_scores.numel()
    ranks = torch.arange(1, n + 1, dtype=torch.float64)
    if n < 2:
        return ranks
    # Start index of each run of equal scores.
    new_run = torch.cat([torch.tensor([True]), sorted_scores[1:] != sorted_scores[:-1]])
    run_starts = torch.nonzero(new_run, as_tuple=False).flatten()
    run_ends = torch.cat([run_starts[1:], torch.tensor([n])])
    for start, end in zip(run_starts.tolist(), run_ends.tolist(), strict=True):
        if end - start > 1:
            ranks[start:end] = ranks[start:end].mean()
    return ranks


def roc_auc_binary(scores, targets) -> float:
    """AUROC for a single binary class, with ties handled by average ranks.

    ``scores`` and ``targets`` are 1-D tensors of equal length; ``scores`` must be
    finite floats and ``targets`` binary (0/1).  Raises if either class is
    absent -- an AUROC with no positive or no negative is undefined, and the
    per-class API reports that rather than returning a number.
    """
    scores = torch.as_tensor(scores)
    targets = torch.as_tensor(targets)
    if scores.ndim != 1:
        raise ValueError(f"scores must be 1-D, got shape {tuple(scores.shape)}")
    if targets.ndim != 1:
        raise ValueError(f"targets must be 1-D, got shape {tuple(targets.shape)}")
    if scores.shape[0] != targets.shape[0]:
        raise ValueError(
            f"scores/targets length mismatch: {scores.shape[0]} vs {targets.shape[0]}"
        )
    if not torch.is_floating_point(scores):
        raise TypeError(f"scores must be floating point, got {scores.dtype}")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must be finite")
    if targets.numel() and not bool(((targets == 0) | (targets == 1)).all()):
        raise ValueError("targets must be binary (0/1)")

    scores = scores.detach().cpu()
    targets = targets.detach().cpu().to(torch.float64)
    n_pos = int(targets.sum().item())
    n_neg = int(targets.numel() - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError(
            "AUROC is undefined without both a positive and a negative sample "
            f"(num_positive={n_pos}, num_negative={n_neg})"
        )

    order = torch.argsort(scores, stable=True)  # ascending
    ranks = _average_ranks(scores[order])
    positive_rank_sum = float(ranks[targets[order] == 1].sum().item())
    return (positive_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


def compute_per_class_auroc(scores, targets, valid_label_mask) -> List[PerClassAUROC]:
    """Compute per-class AUROC over a ``[N, C]`` prediction collection.

    Mirrors :func:`remcil.evaluation.average_precision.compute_per_class_ap`,
    including the mask semantics, so the two metrics are always computed over
    exactly the same positions.
    """
    scores = torch.as_tensor(scores)
    targets = torch.as_tensor(targets)
    mask = torch.as_tensor(valid_label_mask)
    if scores.ndim != 2:
        raise ValueError(f"scores must be 2-D [N, C], got shape {tuple(scores.shape)}")
    if scores.shape != targets.shape or scores.shape != mask.shape:
        raise ValueError(
            f"shape mismatch: scores {tuple(scores.shape)}, targets "
            f"{tuple(targets.shape)}, mask {tuple(mask.shape)}"
        )
    if not torch.is_floating_point(scores):
        raise TypeError(f"scores must be floating point, got {scores.dtype}")
    if not bool(torch.isfinite(scores).all()):
        raise ValueError("scores must be finite")

    mask = mask.to(torch.bool)
    out: List[PerClassAUROC] = []
    for c in range(int(scores.shape[1])):
        keep = mask[:, c]
        s = scores[keep, c]
        t = targets[keep, c]
        num_valid = int(keep.sum().item())
        num_positive = int((t == 1).sum().item()) if num_valid else 0
        num_negative = num_valid - num_positive

        if num_valid == 0:
            reason = "no valid labels"
        elif num_positive == 0:
            reason = "no positive labels"
        elif num_negative == 0:
            reason = "no negative labels"
        else:
            reason = None

        if reason is not None:
            out.append(
                PerClassAUROC(
                    class_index=c,
                    auroc=float("nan"),
                    num_valid=num_valid,
                    num_positive=num_positive,
                    num_negative=num_negative,
                    defined=False,
                    undefined_reason=reason,
                )
            )
            continue

        out.append(
            PerClassAUROC(
                class_index=c,
                auroc=roc_auc_binary(s, t),
                num_valid=num_valid,
                num_positive=num_positive,
                num_negative=num_negative,
                defined=True,
                undefined_reason=None,
            )
        )
    return out
