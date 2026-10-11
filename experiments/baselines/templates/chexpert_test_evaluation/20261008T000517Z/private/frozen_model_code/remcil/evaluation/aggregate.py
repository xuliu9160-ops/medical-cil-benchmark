"""Dimension-balanced aggregation of per-source Average Precision.

The protocol's metric definition is:

* a **shared** (cross-dimensional) class ``c`` -- one supervised by more than one
  source -- has
  ``AP_{t,c} = mean over its supervising sources of AP^{source}_{t,c}``;
* a class supervised by a single source has ``AP_{t,c} = AP^{source}_{t,c}``;
* ``mAUPRC_t = mean over all seen classes of AP_{t,c}``.

Every global class therefore contributes **exactly once**, and a shared class is
never dominated by whichever dataset happens to contribute more test samples.

Which sources contribute to a class is read from the protocol
(``spec.sources_supervising``), not inferred from the data, so a test set that
happens to be missing a class cannot silently change the metric's definition.
Consistent with the rest of the evaluation contract, an undefined per-source AP
(no valid labels, or no positives) **fails fast** rather than being dropped: a
silently dropped source would turn a balanced metric into a single-source one.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from remcil.evaluation.average_precision import PerClassAP, compute_per_class_ap
from remcil.evaluation.cil_metrics import UndefinedMetricError
from remcil.evaluation.predictions import StagePredictions
from remcil.protocol import ProtocolSpec


class AggregationError(ValueError):
    """Raised when per-source APs cannot be aggregated as the protocol requires."""


@dataclass(frozen=True)
class ClassAP:
    """One global class's dimension-balanced AP and its per-source parts.

    Duck-type compatible with :class:`~remcil.evaluation.average_precision.PerClassAP`
    so it can be handed directly to the stage-metric and forgetting functions.
    """

    class_index: int
    average_precision: float
    per_source: Tuple[Tuple[str, PerClassAP], ...]
    contributing_sources: Tuple[str, ...]

    @property
    def defined(self) -> bool:
        return True

    @property
    def undefined_reason(self) -> Optional[str]:
        return None

    @property
    def num_valid(self) -> int:
        return sum(ap.num_valid for _, ap in self.per_source)

    @property
    def num_positive(self) -> int:
        return sum(ap.num_positive for _, ap in self.per_source)

    @property
    def is_shared(self) -> bool:
        return len(self.contributing_sources) > 1

    def source_ap(self, source: str) -> float:
        for name, ap in self.per_source:
            if name == source:
                return ap.average_precision
        raise KeyError(f"class {self.class_index} has no AP for source {source!r}")


def per_source_class_ap(
    predictions: StagePredictions,
) -> Dict[str, List[PerClassAP]]:
    """Per-class AP computed independently inside each source."""
    return {
        name: compute_per_class_ap(preds.scores, preds.targets, preds.valid_label_mask)
        for name, preds in predictions
    }


def aggregate_per_class_ap(
    spec: ProtocolSpec,
    stage: str,
    predictions: StagePredictions,
) -> Tuple[ClassAP, ...]:
    """Dimension-balanced AP for every seen class at ``stage``.

    The result is index-aligned with the cumulative head: entry ``i`` describes
    global class ``i``, and the tuple's length is
    ``spec.cumulative_head_size(stage)``.
    """
    if predictions.stage != stage:
        raise AggregationError(
            f"predictions were collected at stage {predictions.stage!r}, not {stage!r}"
        )
    head_size = spec.cumulative_head_size(stage)
    if predictions.head_size != head_size:
        raise AggregationError(
            f"predictions have head width {predictions.head_size} but stage "
            f"{stage!r} has cumulative head size {head_size}"
        )

    by_source = per_source_class_ap(predictions)
    seen = spec.seen_class_indices(stage)
    results: List[ClassAP] = []

    for index in seen:
        class_name = spec.global_classes[index]
        sources = spec.sources_supervising(class_name)
        if not sources:
            raise AggregationError(
                f"class {class_name!r} (index {index}) is seen at stage {stage!r} "
                "but no source supervises it; the protocol is inconsistent"
            )
        missing = [s for s in sources if s not in by_source]
        if missing:
            raise AggregationError(
                f"class {class_name!r} needs predictions from source(s) "
                f"{missing}, which were not collected"
            )

        parts: List[Tuple[str, PerClassAP]] = []
        for source in sources:
            ap = by_source[source][index]
            if not ap.defined:
                raise UndefinedMetricError(
                    f"class {class_name!r} (index {index}) has an undefined AP on "
                    f"source {source!r}: num_valid={ap.num_valid}, "
                    f"num_positive={ap.num_positive}, reason={ap.undefined_reason!r}. "
                    "A dimension-balanced metric may not silently drop a source."
                )
            parts.append((source, ap))

        balanced = sum(ap.average_precision for _, ap in parts) / len(parts)
        results.append(
            ClassAP(
                class_index=index,
                average_precision=balanced,
                per_source=tuple(parts),
                contributing_sources=tuple(sources),
            )
        )

    return tuple(results)


def macro_mean(values) -> Optional[float]:
    values = list(values)
    if not values:
        return None
    return sum(values) / len(values)


def cumulative_mauprc(per_class: Tuple[ClassAP, ...]) -> float:
    """Macro mean of the dimension-balanced AP over all seen classes."""
    value = macro_mean(c.average_precision for c in per_class)
    if value is None:
        raise AggregationError("cannot compute mAUPRC over an empty class set")
    return value


def shared_class_mauprc(
    spec: ProtocolSpec, per_class: Tuple[ClassAP, ...]
) -> Optional[float]:
    """Macro mean of the balanced AP over the seen cross-dimensional classes."""
    shared = set(spec.shared_class_indices)
    return macro_mean(c.average_precision for c in per_class if c.class_index in shared)


def source_mauprc(
    spec: ProtocolSpec, per_class: Tuple[ClassAP, ...], source: str
) -> Optional[float]:
    """Macro mean of *that source's own* AP over the seen classes it supervises.

    This is the "2D shared mAUPRC" / "3D seen-class mAUPRC" of the protocol's
    reporting requirements: it is a single-dimension view, so it uses the source's
    own AP rather than the balanced one.
    """
    spec.get_source(source)
    return macro_mean(
        c.source_ap(source) for c in per_class if source in c.contributing_sources
    )
