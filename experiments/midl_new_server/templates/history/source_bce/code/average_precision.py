"""Valid-label-aware per-class Average Precision.

The benchmark-wide single-class metric is **non-interpolated Average Precision**
(= AUPRC):

    AP = sum_n (R_n - R_{n-1}) * P_n

where ``(P_n, R_n)`` are the precision / recall points at each *unique* score
threshold (ties are grouped into a single threshold). This is the same formula
used by ``sklearn.metrics.average_precision_score``.

mAUPRC is always the **arithmetic mean over classes** (macro average) — never
micro / sample-weighted / prevalence-weighted / trapezoidal integration.

AP is a ranking metric over **raw logits**; ``sigmoid`` is a monotone transform
that does not change ranking, so the raw logits are used directly and never
interpreted as calibrated probabilities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

import torch


@dataclass(frozen=True)
class PerClassAP:
    """Per-class AP result including its support and undefined status."""

    class_index: int
    average_precision: float
    num_valid: int
    num_positive: int
    num_negative: int
    defined: bool
    undefined_reason: Optional[str]


def _is_binary(t: torch.Tensor) -> bool:
    if t.numel() == 0:
        return True
    return bool(((t == 0) | (t == 1)).all())


def average_precision_binary(scores, targets) -> float:
    """Non-interpolated AP for a single binary class (ties grouped).

    ``scores`` and ``targets`` are 1-D tensors of equal length. ``scores`` must be
    finite floats; ``targets`` must be binary (0/1). Returns ``0.0`` in the
    degenerate zero-positive case; the per-class API marks that case undefined.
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
    if not _is_binary(targets):
        raise ValueError("targets must be binary (0/1)")

    scores = scores.detach().cpu()
    targets = targets.detach().cpu().to(torch.float64)

    n = scores.numel()
    if n == 0:
        return 0.0
    total_pos = int(targets.sum().item())
    if total_pos == 0:
        return 0.0

    order = torch.argsort(scores, descending=True, stable=True)
    s = scores[order]
    t = targets[order]
    cum_tp = torch.cumsum(t, dim=0)
    counts = torch.arange(1, n + 1, dtype=torch.float64)
    precision = cum_tp / counts
    recall = cum_tp / total_pos

    # Group ties: only keep the *last* index of each distinct score group, so the
    # internal ordering of equal-score samples does not affect AP.
    is_last = torch.cat([s[1:] != s[:-1], torch.tensor([True])])
    group_recall = recall[is_last]
    group_precision = precision[is_last]
    prev_recall = torch.cat([torch.zeros(1), group_recall[:-1]])
    ap = float(torch.sum((group_recall - prev_recall) * group_precision).item())
    return ap


def compute_per_class_ap(scores, targets, valid_label_mask) -> List[PerClassAP]:
    """Compute per-class AP over a ``[N, C]`` prediction collection.

    For class ``c``, only samples with ``valid_label_mask[:, c] == True`` are used;
    every ``mask=False`` position is ignored (so invalid placeholders are never
    treated as negatives). A class with no valid labels, no positives, or no negatives is
    reported as ``defined=False`` with a reason (not silently zeroed).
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
    if mask.dtype != torch.bool:
        raise TypeError(f"valid_label_mask must be torch.bool, got {mask.dtype}")
    if not _is_binary(targets[mask]):
        raise ValueError("targets at valid positions must be binary (0/1)")

    scores = scores.detach().cpu()
    targets = targets.detach().cpu()
    mask = mask.detach().cpu()

    n, c = scores.shape
    results: List[PerClassAP] = []
    for cls in range(c):
        m = mask[:, cls]
        num_valid = int(m.sum().item())
        if num_valid == 0:
            results.append(PerClassAP(cls, 0.0, 0, 0, 0, False, "no_valid_labels"))
            continue
        s_cls = scores[m, cls]
        t_cls = targets[m, cls]
        num_positive = int((t_cls == 1).sum().item())
        num_negative = num_valid - num_positive
        if num_positive == 0:
            results.append(
                PerClassAP(
                    cls, 0.0, num_valid, 0, num_negative, False, "no_positive_labels"
                )
            )
            continue
        if num_negative == 0:
            results.append(
                PerClassAP(
                    cls, 0.0, num_valid, num_positive, 0, False, "no_negative_labels"
                )
            )
            continue
        ap = average_precision_binary(s_cls, t_cls)
        results.append(
            PerClassAP(cls, ap, num_valid, num_positive, num_negative, True, None)
        )
    return results
