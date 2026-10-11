"""The batch contract: per-source batches, sample provenance, and mixed steps.

Three objects live here.

``BatchProvenance``
    Tensor-free, per-sample metadata that travels with every batch: sample /
    patient / study identity, which protocol source the sample came from, which
    stage its labels were encoded at, and which benchmark split it belongs to.
    Provenance is what lets a replay buffer prove -- rather than be told -- that
    a record is legal (``source_stage < current stage``, ``split == "train"``),
    and what lets patient-level leakage be checked in code.

``SourceBatch``
    One collated batch of samples that share a tensor rank. Labels are
    global-length; ``x`` has the rank the protocol declares for that source.

``MixedStageBatch``
    Exactly one logical training step's worth of current-stage data: one
    ``SourceBatch`` per declared source, in protocol source order.

None of these ever reach ``model.forward()``. The model receives only ``x``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Dict, Iterator, Mapping, Sequence, Tuple

import torch

from remcil.protocol import ProtocolSpec

TRAIN_SPLIT = "train"
DEV_SPLIT = "dev"
TEST_SPLIT = "test"
LEGAL_SPLITS = frozenset({TRAIN_SPLIT, DEV_SPLIT, TEST_SPLIT})


class BatchContractError(ValueError):
    """Raised when a batch violates the batch contract."""


class SupervisionScopeError(ValueError):
    """A batch carries a valid label outside its declared supervision scope."""


# ---------------------------------------------------------------------------
# Provenance
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BatchProvenance:
    """Per-sample, tensor-free provenance for a batch of ``B`` samples.

    Every field is a length-``B`` tuple. They are per-sample (not per-batch)
    because a replay batch legitimately mixes source stages and sources: it is
    grouped only by tensor rank.

    ``sample_id`` must be stable and hashable; it is the reservoir's storage
    unit identity. It is never assumed to be an ``int``.
    """

    sample_id: Tuple[Any, ...]
    patient_id: Tuple[Any, ...]
    study_id: Tuple[Any, ...]
    source: Tuple[str, ...]
    source_stage: Tuple[str, ...]
    split: Tuple[str, ...]

    def __post_init__(self) -> None:
        n = len(self.sample_id)
        for name in ("patient_id", "study_id", "source", "source_stage", "split"):
            if len(getattr(self, name)) != n:
                raise BatchContractError(
                    f"provenance field {name!r} has length "
                    f"{len(getattr(self, name))}, expected {n}"
                )
        for s in self.split:
            if s not in LEGAL_SPLITS:
                raise BatchContractError(
                    f"illegal split {s!r}; legal: {sorted(LEGAL_SPLITS)}"
                )
        if len(set(self.sample_id)) != n:
            raise BatchContractError("duplicate sample_id within one batch")

    def __len__(self) -> int:
        return len(self.sample_id)

    def sample(self, i: int) -> Dict[str, Any]:
        """Provenance of one sample as a plain dict."""
        return {
            "sample_id": self.sample_id[i],
            "patient_id": self.patient_id[i],
            "study_id": self.study_id[i],
            "source": self.source[i],
            "source_stage": self.source_stage[i],
            "split": self.split[i],
        }

    def subset(self, indices: Sequence[int]) -> "BatchProvenance":
        return BatchProvenance(
            sample_id=tuple(self.sample_id[i] for i in indices),
            patient_id=tuple(self.patient_id[i] for i in indices),
            study_id=tuple(self.study_id[i] for i in indices),
            source=tuple(self.source[i] for i in indices),
            source_stage=tuple(self.source_stage[i] for i in indices),
            split=tuple(self.split[i] for i in indices),
        )

    def unique(self, field: str) -> str:
        """The single value of ``field``; raises if the batch is heterogeneous."""
        values = set(getattr(self, field))
        if len(values) != 1:
            raise BatchContractError(
                f"provenance field {field!r} is not homogeneous: {sorted(values)}"
            )
        return next(iter(values))

    @staticmethod
    def concat(parts: Sequence["BatchProvenance"]) -> "BatchProvenance":
        return BatchProvenance(
            sample_id=tuple(v for p in parts for v in p.sample_id),
            patient_id=tuple(v for p in parts for v in p.patient_id),
            study_id=tuple(v for p in parts for v in p.study_id),
            source=tuple(v for p in parts for v in p.source),
            source_stage=tuple(v for p in parts for v in p.source_stage),
            split=tuple(v for p in parts for v in p.split),
        )


def provenance_from_samples(samples: Sequence[Mapping[str, Any]]) -> BatchProvenance:
    """Build a :class:`BatchProvenance` from per-sample dicts."""
    return BatchProvenance(
        sample_id=tuple(s["sample_id"] for s in samples),
        patient_id=tuple(s["patient_id"] for s in samples),
        study_id=tuple(s["study_id"] for s in samples),
        source=tuple(s["source"] for s in samples),
        source_stage=tuple(s["source_stage"] for s in samples),
        split=tuple(s["split"] for s in samples),
    )


# ---------------------------------------------------------------------------
# SourceBatch
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceBatch:
    """A collated batch of same-rank samples plus its provenance.

    ``x``                 ``[B, ...]``, rank equal to the source's declared
                          ``tensor_rank``.
    ``target``            ``[B, num_global_classes]`` float.
    ``valid_label_mask``  ``[B, num_global_classes]`` bool.
    """

    x: torch.Tensor
    target: torch.Tensor
    valid_label_mask: torch.Tensor
    provenance: BatchProvenance

    def __post_init__(self) -> None:
        b = self.x.shape[0]
        if self.target.shape[0] != b or self.valid_label_mask.shape[0] != b:
            raise BatchContractError(
                "x / target / valid_label_mask disagree on batch size: "
                f"{b}, {self.target.shape[0]}, {self.valid_label_mask.shape[0]}"
            )
        if len(self.provenance) != b:
            raise BatchContractError(
                f"provenance has {len(self.provenance)} entries for a batch of {b}"
            )
        if self.target.shape != self.valid_label_mask.shape:
            raise BatchContractError(
                f"target {tuple(self.target.shape)} and valid_label_mask "
                f"{tuple(self.valid_label_mask.shape)} must have the same shape"
            )
        if self.valid_label_mask.dtype != torch.bool:
            raise BatchContractError(
                f"valid_label_mask must be torch.bool, got {self.valid_label_mask.dtype}"
            )
        if not torch.is_floating_point(self.target):
            raise BatchContractError("target must be a floating-point tensor")

    @property
    def batch_size(self) -> int:
        return int(self.x.shape[0])

    @property
    def tensor_rank(self) -> int:
        return int(self.x.ndim)

    @property
    def num_global_classes(self) -> int:
        return int(self.target.shape[1])

    @property
    def num_valid_labels(self) -> int:
        return int(self.valid_label_mask.sum().item())

    @property
    def device(self) -> torch.device:
        return self.x.device

    def replace_tensors(self, **kwargs) -> "SourceBatch":
        return replace(self, **kwargs)

    def subset(self, indices: Sequence[int]) -> "SourceBatch":
        idx = torch.as_tensor(list(indices), dtype=torch.long, device=self.x.device)
        return SourceBatch(
            x=self.x.index_select(0, idx),
            target=self.target.index_select(0, idx),
            valid_label_mask=self.valid_label_mask.index_select(0, idx),
            provenance=self.provenance.subset(list(indices)),
        )


def collate_source_batch(samples: Sequence[Mapping[str, Any]]) -> SourceBatch:
    """Collate per-sample dicts (as produced by a dataset) into a SourceBatch."""
    if len(samples) == 0:
        raise BatchContractError("cannot collate an empty sample list")
    return SourceBatch(
        x=torch.stack([s["x"] for s in samples]),
        target=torch.stack([s["target"] for s in samples]),
        valid_label_mask=torch.stack([s["valid_label_mask"] for s in samples]),
        provenance=provenance_from_samples(samples),
    )


# ---------------------------------------------------------------------------
# MixedStageBatch
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class MixedStageBatch:
    """One logical training step: exactly one SourceBatch per declared source.

    The order of ``items`` is the protocol's declared source order, so the
    per-source forward order is deterministic and identical for every method.
    """

    items: Tuple[Tuple[str, SourceBatch], ...]

    def __post_init__(self) -> None:
        names = [name for name, _ in self.items]
        if len(names) == 0:
            raise BatchContractError("a mixed batch must contain at least one source")
        if len(set(names)) != len(names):
            raise BatchContractError(f"duplicate source in mixed batch: {names}")

    def __len__(self) -> int:
        return len(self.items)

    def __iter__(self) -> Iterator[Tuple[str, SourceBatch]]:
        return iter(self.items)

    @property
    def source_names(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.items)

    def get(self, source: str) -> SourceBatch:
        for name, batch in self.items:
            if name == source:
                return batch
        raise KeyError(f"mixed batch has no source {source!r}")

    @property
    def total_batch_size(self) -> int:
        return sum(b.batch_size for _, b in self.items)

    @property
    def total_valid_labels(self) -> int:
        return sum(b.num_valid_labels for _, b in self.items)

    @classmethod
    def from_mapping(
        cls, spec: ProtocolSpec, batches: Mapping[str, SourceBatch]
    ) -> "MixedStageBatch":
        """Build a mixed batch in the protocol's declared source order.

        Every declared source must be present: a logical step always carries
        current-stage data from all sources, so a missing source is a pipeline
        bug rather than a degenerate step.
        """
        missing = set(spec.source_names) - set(batches)
        if missing:
            raise BatchContractError(
                f"mixed batch is missing source(s) {sorted(missing)}; every "
                "declared source must appear in every logical step"
            )
        extra = set(batches) - set(spec.source_names)
        if extra:
            raise BatchContractError(
                f"mixed batch has undeclared source(s) {sorted(extra)}"
            )
        return cls(items=tuple((name, batches[name]) for name in spec.source_names))


# ---------------------------------------------------------------------------
# Contract validation
# ---------------------------------------------------------------------------
def assert_rank_matches_source(
    spec: ProtocolSpec, batch: SourceBatch, source: str
) -> None:
    """The batch tensor rank must equal the source's declared ``tensor_rank``."""
    expected = spec.get_source(source).tensor_rank
    if batch.tensor_rank != expected:
        raise BatchContractError(
            f"source {source!r} declares tensor_rank {expected} but the batch has "
            f"rank {batch.tensor_rank}"
        )


def assert_global_label_width(spec: ProtocolSpec, batch: SourceBatch) -> None:
    if batch.num_global_classes != spec.num_classes:
        raise BatchContractError(
            f"batch labels have width {batch.num_global_classes}, expected the "
            f"global class count {spec.num_classes}"
        )


def assert_supervision_scope(
    spec: ProtocolSpec,
    batch: SourceBatch,
    stage: str,
    source: str,
) -> None:
    """Every valid label must lie inside ``(stage, source)``'s supervision scope.

    This is the single shared guard for *current-stage* data. Every method must
    use it, so that no method silently accepts supervision the protocol forbids
    and no two methods disagree about what "legal" means.
    """
    allowed = torch.zeros(spec.num_classes, dtype=torch.bool)
    indices = list(spec.supervised_class_indices(stage, source))
    if indices:
        allowed[indices] = True
    allowed = allowed.to(device=batch.valid_label_mask.device)
    width = batch.num_global_classes
    illegal = batch.valid_label_mask & ~allowed[:width]
    if bool(illegal.any()):
        bad = torch.where(illegal.any(dim=0))[0].tolist()
        raise SupervisionScopeError(
            f"batch from source {source!r} at stage {stage!r} has valid labels "
            f"for class(es) {bad}, which are outside its supervision scope "
            f"{sorted(indices)}"
        )


def assert_provenance_matches(
    batch: SourceBatch, stage: str, source: str, split: str = TRAIN_SPLIT
) -> None:
    """Per-sample provenance must agree with the claimed (stage, source, split)."""
    for i in range(len(batch.provenance)):
        p = batch.provenance.sample(i)
        if p["source"] != source or p["source_stage"] != stage or p["split"] != split:
            raise BatchContractError(
                f"sample {p['sample_id']!r} claims "
                f"(source={p['source']!r}, stage={p['source_stage']!r}, "
                f"split={p['split']!r}) but the batch claims "
                f"(source={source!r}, stage={stage!r}, split={split!r})"
            )


def assert_current_mixed_batch(
    spec: ProtocolSpec, mixed: MixedStageBatch, stage: str
) -> None:
    """Full contract check for one current-stage logical step."""
    if mixed.source_names != spec.source_names:
        raise BatchContractError(
            f"mixed batch sources {mixed.source_names} do not match the protocol's "
            f"declared order {spec.source_names}"
        )
    for source, batch in mixed:
        assert_rank_matches_source(spec, batch, source)
        assert_global_label_width(spec, batch)
        assert_supervision_scope(spec, batch, stage, source)
        assert_provenance_matches(batch, stage, source, TRAIN_SPLIT)


def prefix_slice_labels(
    target: torch.Tensor, valid_label_mask: torch.Tensor, head_size: int
):
    """Prefix-slice global-length batch labels to the current head size.

    Batch analog of ``slice_labels_for_head``: it slices the class dimension
    only and never recomputes a stage or source mask, so replay provenance is
    preserved exactly.
    """
    if head_size > target.shape[1]:
        raise BatchContractError(
            f"head_size {head_size} exceeds global label width {target.shape[1]}"
        )
    return target[:, :head_size], valid_label_mask[:, :head_size]
