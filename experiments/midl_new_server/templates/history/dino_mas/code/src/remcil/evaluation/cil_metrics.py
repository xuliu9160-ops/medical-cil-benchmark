"""Class-incremental stage metrics and class-wise forgetting.

Class groups (old / new / all-seen) are derived **only** from the protocol
protocol spec and the current stage — never from hardcoded index ranges or class-name
strings. All group metrics are macro (arithmetic) means of per-class AP.

* Old mAUPRC = mean AP over old classes (empty -> ``None``).
* New mAUPRC = mean AP over classes introduced at this stage.
* Macro-All = mean AP over all seen classes (never ``(old+new)/2``).
* Old/New harmonic mean ``H = 2*Old*New/(Old+New)`` (``None`` at T0; ``0`` when
  ``Old+New == 0``).

Group metrics **fail fast** if a requested group contains an undefined class
(no valid labels or no positives); an undefined class is never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Optional, Tuple

from remcil.evaluation.average_precision import PerClassAP
from remcil.protocol import ProtocolSpec


class UndefinedMetricError(ValueError):
    """A group metric requested over a class with undefined AP."""


class ForgettingHistoryError(ValueError):
    """Forgetting requested for an old class with no prior AP measurement."""


@dataclass(frozen=True)
class StageMetrics:
    current_stage: str
    old_mauprc: Optional[float]
    new_mauprc: Optional[float]
    macro_all: float
    old_new_harmonic: Optional[float]
    per_class: Tuple[PerClassAP, ...]


@dataclass(frozen=True)
class ClassForgetting:
    class_index: int
    prior_best: float
    current_ap: float
    forgetting: float


@dataclass(frozen=True)
class ForgettingResult:
    current_stage: str
    macro_forgetting: Optional[float]
    per_class: Tuple[ClassForgetting, ...]


def _group_mean(spec, per_class, indices, group_name: str) -> Optional[float]:
    if not indices:
        return None
    total = 0.0
    for i in indices:
        pc = per_class[i]
        if not pc.defined:
            raise UndefinedMetricError(
                f"{group_name} group contains undefined class "
                f"{spec.global_classes[i]!r} (index {i}): "
                f"num_valid={pc.num_valid}, num_positive={pc.num_positive}, "
                f"reason={pc.undefined_reason!r}"
            )
        total += pc.average_precision
    return total / len(indices)


def compute_stage_metrics(
    spec: ProtocolSpec,
    current_stage,
    per_class,
) -> StageMetrics:
    """Compute old/new/all/harmonic group metrics for ``current_stage``.

    ``per_class`` is indexed by global class index (length == head size at
    ``current_stage``); entry ``per_class[i]`` describes class ``i`` (a seen class).
    """
    seen = spec.seen_class_indices(current_stage)
    new = spec.introduced_class_indices(current_stage)
    new_set = set(new)
    old = tuple(i for i in seen if i not in new_set)

    if len(per_class) != len(seen):
        raise ValueError(
            f"per_class has {len(per_class)} entries but head size at "
            f"{current_stage!r} is {len(seen)}"
        )

    old_mauprc = _group_mean(spec, per_class, old, "old")
    new_mauprc = _group_mean(spec, per_class, new, "new")
    macro_all = _group_mean(spec, per_class, seen, "all")
    assert macro_all is not None  # every stage has at least one seen class

    if old_mauprc is None or new_mauprc is None:
        harmonic = None
    elif (old_mauprc + new_mauprc) == 0.0:
        harmonic = 0.0
    else:
        harmonic = 2.0 * old_mauprc * new_mauprc / (old_mauprc + new_mauprc)

    return StageMetrics(
        current_stage=str(current_stage),
        old_mauprc=old_mauprc,
        new_mauprc=new_mauprc,
        macro_all=macro_all,
        old_new_harmonic=harmonic,
        per_class=tuple(per_class),
    )


def compute_forgetting(
    spec: ProtocolSpec,
    current_stage,
    stage_history: Iterable,
    current_per_class,
) -> ForgettingResult:
    """Compute class-wise forgetting (historical max minus current AP).

    For an old class ``c`` at ``current_stage``::

        F_c = max_{k < t, c seen at k} AP_c(k)  -  AP_c(t)

    and the macro forgetting is the mean over old classes. Values are **not**
    clamped to zero (a negative forgetting = positive backward transfer).

    ``stage_history`` is an iterable of ``(stage_name, per_class)`` pairs where
    ``per_class`` is indexed by global class index (length == head size at that
    stage). A class that has no prior defined AP measurement raises rather than
    being silently skipped.
    """
    seen = spec.seen_class_indices(current_stage)
    new_set = set(spec.introduced_class_indices(current_stage))
    old = tuple(i for i in seen if i not in new_set)

    if not old:
        return ForgettingResult(
            current_stage=str(current_stage), macro_forgetting=None, per_class=()
        )

    if len(current_per_class) != len(seen):
        raise ValueError(
            f"current_per_class has {len(current_per_class)} entries but head size "
            f"at {current_stage!r} is {len(seen)}"
        )

    per_class_forgetting = []
    for i in old:
        best = None
        for stage_name, per_class in stage_history:
            if i not in spec.seen_class_indices(stage_name):
                continue
            pc = per_class[i]
            if not pc.defined:
                continue
            v = pc.average_precision
            best = v if best is None else max(best, v)
        if best is None:
            raise ForgettingHistoryError(
                f"old class {spec.global_classes[i]!r} (index {i}) has no "
                "prior AP measurement"
            )
        current_pc = current_per_class[i]
        if not current_pc.defined:
            raise UndefinedMetricError(
                f"old class {spec.global_classes[i]!r} (index {i}) is undefined "
                f"at current stage: reason={current_pc.undefined_reason!r}"
            )
        per_class_forgetting.append(
            ClassForgetting(
                class_index=i,
                prior_best=best,
                current_ap=current_pc.average_precision,
                forgetting=best - current_pc.average_precision,
            )
        )

    macro = sum(c.forgetting for c in per_class_forgetting) / len(per_class_forgetting)
    return ForgettingResult(
        current_stage=str(current_stage),
        macro_forgetting=macro,
        per_class=tuple(per_class_forgetting),
    )


# ---------------------------------------------------------------------------
# Backward transfer
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class StageBackwardTransfer:
    """One term of the BWT sum: stage ``j``, measured at ``j`` and at the end."""

    stage: str
    metric_at_own_stage: float  # R_{j,j}
    metric_at_final_stage: float  # R_{T,j}
    backward_transfer: float  # R_{T,j} - R_{j,j}


@dataclass(frozen=True)
class BackwardTransferResult:
    final_stage: str
    backward_transfer: Optional[float]
    per_stage: Tuple[StageBackwardTransfer, ...]


def stage_group_metric(spec: ProtocolSpec, stage, per_class) -> Optional[float]:
    """Macro mean AP over the classes *introduced* at ``stage``.

    This is the per-stage quantity the backward-transfer matrix is built from:
    the group "what stage j taught", scored by whichever model is being asked.
    """
    return _group_mean(
        spec,
        per_class,
        spec.introduced_class_indices(stage),
        f"introduced-at-{stage}",
    )


def compute_backward_transfer(
    spec: ProtocolSpec,
    evaluations: Iterable,
) -> BackwardTransferResult:
    """Backward transfer, [R19] (GEM, Lopez-Paz & Ranzato) Eq. 3.

    GEM defines, over a matrix ``R`` in which ``R[i][j]`` is the test performance
    on task ``j`` after finishing task ``i``::

        BWT = 1/(T-1) * sum_{i=1..T-1} ( R[T][i] - R[i][i] )

    i.e. how much the *final* model's performance on each earlier task differs
    from that task's performance immediately after it was learned.  Negative BWT
    is forgetting; positive BWT is genuine backward transfer.

    **Two documented adaptations**, because GEM's tasks are single-label
    classification and ours are multi-label class-incremental stages:

    1. GEM's ``R[i][j]`` is *test classification accuracy*; ours is the macro
       mean AP over the classes introduced at stage ``j``.  This substitutes the
       benchmark's own primary metric (D-E5) for accuracy and changes nothing
       about the formula.
    2. GEM's "task ``j``" is a disjoint label set; ours is the set of classes
       introduced at stage ``j``, which is likewise disjoint across stages
       because the class order is a partition.

    Nothing else is changed: the sum runs over the ``T-1`` non-final stages, the
    difference is taken in the same direction, and the result is **not clamped**.

    ``evaluations`` is an ordered iterable of ``(stage_name, per_class)`` pairs,
    one row of ``R`` per stage, in stage order: entry ``i`` is the evaluation
    performed after training stage ``i``, and ``per_class`` is indexed by global
    class index (length == head size at that stage).  The last entry is the final
    model, so ``R[T][j]`` is read from it.

    This deliberately differs from :func:`compute_forgetting`, which uses the
    max-over-history convention of [R20].  They are different quantities and both
    are required by section 9.3; neither is a substitute for the other.
    """
    rows = [(str(stage), per_class) for stage, per_class in evaluations]
    if len(rows) < 2:
        return BackwardTransferResult(
            final_stage=rows[-1][0] if rows else "",
            backward_transfer=None,
            per_stage=(),
        )

    final_stage, final_per_class = rows[-1]
    terms = []
    for stage_name, own_per_class in rows[:-1]:
        own = stage_group_metric(spec, stage_name, own_per_class)
        final = stage_group_metric(spec, stage_name, final_per_class)
        if own is None or final is None:
            raise UndefinedMetricError(
                f"stage {stage_name!r} introduced no classes, so its backward "
                "transfer term is undefined"
            )
        terms.append(
            StageBackwardTransfer(
                stage=stage_name,
                metric_at_own_stage=own,
                metric_at_final_stage=final,
                backward_transfer=final - own,
            )
        )

    return BackwardTransferResult(
        final_stage=final_stage,
        backward_transfer=sum(t.backward_transfer for t in terms) / len(terms),
        per_stage=tuple(terms),
    )
