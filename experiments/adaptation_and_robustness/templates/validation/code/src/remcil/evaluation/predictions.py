"""Task-free, per-source prediction collection.

Predictions are collected **per source and never pooled across sources**. That
is not a stylistic choice: five of the eighteen labels are supervised by both a
native-2D and a native-3D source, and pooling their samples into one score
matrix would make each shared label's AP dominated by whichever dataset
contributed more samples. The dimension-balanced metric defined in the protocol
requires the two per-source APs to exist separately (see
``remcil.evaluation.aggregate``).

The model is always called as ``model(batch.x)`` -- never with a stage, task,
source or dataset identity -- and 2D/3D routing is decided solely by ``x.ndim``.
Labels are global-length in the batch and are prefix-sliced to the current head
size, with exactly the same semantics as training: slicing only, never a mask
recomputation.

Collection preserves model state: it switches to ``eval()`` under
``torch.inference_mode()`` and restores the prior training/eval mode afterwards;
it never mutates parameters or buffers.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple

import torch

from remcil.data.batch import BatchProvenance, prefix_slice_labels
from remcil.protocol import ProtocolSpec


class PredictionError(ValueError):
    """Raised when prediction collection violates its contract."""


@dataclass(frozen=True)
class SourcePredictions:
    """All predictions for one source: ``scores/targets/mask`` are ``[N, C]``."""

    source: str
    scores: torch.Tensor
    targets: torch.Tensor
    valid_label_mask: torch.Tensor
    provenance: BatchProvenance

    @property
    def num_samples(self) -> int:
        return int(self.scores.shape[0])

    @property
    def head_size(self) -> int:
        return int(self.scores.shape[1])

    def valid_count(self, class_index: int) -> int:
        if class_index >= self.head_size:
            return 0
        return int(self.valid_label_mask[:, class_index].sum().item())


@dataclass(frozen=True)
class StagePredictions:
    """One evaluation point: per-source predictions at one stage."""

    stage: str
    items: Tuple[Tuple[str, SourcePredictions], ...]

    def __iter__(self):
        return iter(self.items)

    @property
    def source_names(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.items)

    def get(self, source: str) -> SourcePredictions:
        for name, preds in self.items:
            if name == source:
                return preds
        raise KeyError(f"no predictions collected for source {source!r}")

    @property
    def head_size(self) -> int:
        sizes = {p.head_size for _, p in self.items}
        if len(sizes) != 1:
            raise PredictionError(
                f"per-source predictions disagree on head size: {sorted(sizes)}"
            )
        return next(iter(sizes))


def collect_source_predictions(model, loader, source: str) -> SourcePredictions:
    """Collect every prediction a single-source loader produces.

    ``loader`` must yield :class:`~remcil.data.batch.SourceBatch` objects whose
    provenance agrees with ``source``.
    """
    was_training = model.training
    model.eval()
    scores_list = []
    targets_list = []
    masks_list = []
    provenances = []
    try:
        with torch.inference_mode():
            for batch in loader:
                declared = set(batch.provenance.source)
                if declared != {source}:
                    raise PredictionError(
                        f"loader for source {source!r} produced a batch whose "
                        f"provenance says {sorted(declared)}"
                    )
                # Import here: training.__init__ also exports the runner.
                from remcil.training.device import to_model

                batch = to_model(model, batch)
                logits = model(batch.x)
                head_size = int(logits.shape[1])
                t, m = prefix_slice_labels(
                    batch.target, batch.valid_label_mask, head_size
                )
                scores_list.append(logits.detach().clone().cpu())
                targets_list.append(t.detach().clone().cpu())
                masks_list.append(m.detach().clone().cpu())
                provenances.append(batch.provenance)
    finally:
        model.train(was_training)

    if not scores_list:
        raise PredictionError(f"loader for source {source!r} produced no batches")

    return SourcePredictions(
        source=source,
        scores=torch.cat(scores_list, dim=0),
        targets=torch.cat(targets_list, dim=0),
        valid_label_mask=torch.cat(masks_list, dim=0),
        provenance=BatchProvenance.concat(provenances),
    )


def collect_stage_predictions(
    model,
    spec: ProtocolSpec,
    loaders: Mapping[str, Iterable],
    stage: str,
) -> StagePredictions:
    """Collect per-source predictions for every declared source at ``stage``.

    Every declared source must have a loader: a missing source would silently
    remove that dimension from the dimension-balanced metric.
    """
    missing = set(spec.source_names) - set(loaders)
    if missing:
        raise PredictionError(
            f"stage evaluation is missing test loader(s) for {sorted(missing)}"
        )
    extra = set(loaders) - set(spec.source_names)
    if extra:
        raise PredictionError(
            f"stage evaluation has undeclared test loader(s) {sorted(extra)}"
        )
    spec.get_stage(stage)  # validate the stage name

    items = tuple(
        (name, collect_source_predictions(model, loaders[name], name))
        for name in spec.source_names
    )
    result = StagePredictions(stage=stage, items=items)
    _ = result.head_size  # asserts agreement across sources
    return result
