"""One stage's complete evaluation report.

Bundles the protocol's required reporting quantities for a single evaluation
point:

* dimension-balanced per-class AP (each global class counted exactly once);
* cumulative ``mAUPRC_t`` over all seen classes;
* the shared (cross-dimensional) subset's ``mAUPRC``;
* each source's own single-dimension ``mAUPRC`` over the seen classes it
  supervises (the "2D shared" and "3D seen-class" views);
* the old / new / macro-all group metrics and their harmonic mean;
* class-wise and macro forgetting against the stage history.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

from remcil.evaluation.aggregate import (
    ClassAP,
    aggregate_per_class_ap,
    cumulative_mauprc,
    shared_class_mauprc,
    source_mauprc,
)
from remcil.evaluation.cil_metrics import (
    ForgettingResult,
    StageMetrics,
    compute_forgetting,
    compute_stage_metrics,
)
from remcil.evaluation.predictions import StagePredictions
from remcil.protocol import ProtocolSpec


@dataclass(frozen=True)
class StageEvaluation:
    """Everything reported for one stage."""

    stage: str
    per_class: Tuple[ClassAP, ...]
    cumulative_mauprc: float
    shared_mauprc: Optional[float]
    per_source_mauprc: Tuple[Tuple[str, Optional[float]], ...]
    group_metrics: StageMetrics
    forgetting: Optional[ForgettingResult]

    @property
    def old_mauprc(self) -> Optional[float]:
        return self.group_metrics.old_mauprc

    @property
    def new_mauprc(self) -> Optional[float]:
        return self.group_metrics.new_mauprc

    @property
    def old_new_harmonic(self) -> Optional[float]:
        return self.group_metrics.old_new_harmonic

    @property
    def average_forgetting(self) -> Optional[float]:
        return None if self.forgetting is None else self.forgetting.macro_forgetting

    def history_entry(self) -> Tuple[str, Tuple[ClassAP, ...]]:
        """The ``(stage, per_class)`` pair to append to a forgetting history."""
        return (self.stage, self.per_class)

    def to_dict(self) -> dict:
        """JSON-compatible summary (per-class detail included)."""
        return {
            "stage": self.stage,
            "cumulative_mauprc": self.cumulative_mauprc,
            "shared_mauprc": self.shared_mauprc,
            "per_source_mauprc": {n: v for n, v in self.per_source_mauprc},
            "old_mauprc": self.old_mauprc,
            "new_mauprc": self.new_mauprc,
            "macro_all": self.group_metrics.macro_all,
            "old_new_harmonic": self.old_new_harmonic,
            "average_forgetting": self.average_forgetting,
            "per_class": [
                {
                    "class_index": c.class_index,
                    "average_precision": c.average_precision,
                    "is_shared": c.is_shared,
                    "per_source": {n: ap.average_precision for n, ap in c.per_source},
                }
                for c in self.per_class
            ],
        }


def evaluate_stage(
    spec: ProtocolSpec,
    stage: str,
    predictions: StagePredictions,
    history: Optional[Sequence[Tuple[str, Sequence[ClassAP]]]] = None,
) -> StageEvaluation:
    """Compute the full report for one stage.

    ``history`` is the sequence of earlier stages' ``(stage, per_class)`` pairs
    (see :meth:`StageEvaluation.history_entry`). Forgetting is ``None`` at the
    first stage (there are no old classes) and also when no history is supplied,
    which is the "evaluate one stage in isolation" case. A formal run always
    passes the accumulated history, and the runner asserts that forgetting is
    present after the first stage. A history that *is* supplied but lacks a
    prior measurement for an old class still fails fast.
    """
    per_class = aggregate_per_class_ap(spec, stage, predictions)
    group = compute_stage_metrics(spec, stage, per_class)

    forgetting: Optional[ForgettingResult] = None
    if not spec.is_first_stage(stage) and history:
        forgetting = compute_forgetting(spec, stage, history, per_class)

    return StageEvaluation(
        stage=stage,
        per_class=per_class,
        cumulative_mauprc=cumulative_mauprc(per_class),
        shared_mauprc=shared_class_mauprc(spec, per_class),
        per_source_mauprc=tuple(
            (name, source_mauprc(spec, per_class, name)) for name in spec.source_names
        ),
        group_metrics=group,
        forgetting=forgetting,
    )
