"""What a memory stores: one provenance-carrying record per stored sample.

This module is deliberately **mechanism-free**. It says how a stored sample is
represented and what must be true of it; it says nothing about *why* a method
stores samples, what it stores alongside them, or how it uses them. Those are
method decisions and live on the method branches.

The reason this lives in the core at all is a defect found in the retired
implementation: the two memory-based methods each carried their own record type,
and the two had **diverged** -- one recorded the sample's provenance and the
other did not, so one of them could not prove that its memory contained only
training data from earlier stages. A shared record type makes "ER and DER++
store and sample identically" structural rather than aspirational.

Invariants enforced at construction
-----------------------------------

* every tensor is detached and on CPU -- a memory must not pin accelerator
  memory, and its ``state_dict`` must be checkpointable as-is;
* ``split == "train"``: dev and test data can never enter a memory, and this is
  checked on the record itself rather than trusted from a caller argument;
* labels are global-length and the mask is ``torch.bool``;
* ``x`` carries no batch dimension, and its rank is recorded so that a draw can
  group same-rank records before stacking them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any, Mapping, Sequence

import torch

from remcil.data.batch import TRAIN_SPLIT, SourceBatch


class MemoryRecordError(ValueError):
    """Raised when a stored record violates the memory record contract."""


@dataclass(frozen=True)
class MemoryRecord:
    """One stored sample.

    ``payload`` holds method-specific per-sample tensors -- DER++'s stored
    logits and their validity mask, for example. The core never interprets it;
    it only guarantees that it is detached, CPU-resident, hashable for
    checkpointing, and carried through a draw untouched.
    """

    sample_id: Any
    patient_id: Any
    study_id: Any
    source: str
    source_stage: str
    x: torch.Tensor
    target: torch.Tensor
    valid_label_mask: torch.Tensor
    split: str = TRAIN_SPLIT
    payload: Mapping[str, torch.Tensor] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.split != TRAIN_SPLIT:
            raise MemoryRecordError(
                f"a memory may only hold training data; record "
                f"{self.sample_id!r} declares split {self.split!r}"
            )
        for name in ("source", "source_stage"):
            value = getattr(self, name)
            if not isinstance(value, str) or value == "":
                raise MemoryRecordError(f"{name} must be a non-empty string")
        if self.target.shape != self.valid_label_mask.shape:
            raise MemoryRecordError(
                f"record {self.sample_id!r}: target {tuple(self.target.shape)} and "
                f"valid_label_mask {tuple(self.valid_label_mask.shape)} disagree"
            )
        if self.target.ndim != 1:
            raise MemoryRecordError(
                f"record {self.sample_id!r}: labels must be 1-D global-length "
                f"vectors, got {tuple(self.target.shape)}"
            )
        if self.valid_label_mask.dtype != torch.bool:
            raise MemoryRecordError(
                f"record {self.sample_id!r}: valid_label_mask must be torch.bool"
            )
        if not torch.is_floating_point(self.target):
            raise MemoryRecordError(
                f"record {self.sample_id!r}: target must be floating point"
            )
        for label, tensor in self._tensors():
            if tensor.device.type != "cpu":
                raise MemoryRecordError(
                    f"record {self.sample_id!r}: {label} is on {tensor.device}; "
                    "a memory must be CPU-resident"
                )
            if tensor.requires_grad:
                raise MemoryRecordError(
                    f"record {self.sample_id!r}: {label} still requires grad; "
                    "stored tensors must be detached"
                )
        object.__setattr__(self, "payload", MappingProxyType(dict(self.payload)))

    def _tensors(self):
        yield "x", self.x
        yield "target", self.target
        yield "valid_label_mask", self.valid_label_mask
        for key, tensor in self.payload.items():
            if not isinstance(tensor, torch.Tensor):
                raise MemoryRecordError(
                    f"record {self.sample_id!r}: payload[{key!r}] must be a tensor"
                )
            yield f"payload[{key!r}]", tensor

    @property
    def tensor_rank(self) -> int:
        """Rank this record would have once collated (``x.ndim + 1``)."""
        return int(self.x.ndim) + 1

    @property
    def num_global_classes(self) -> int:
        return int(self.target.shape[0])

    def tensor_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for _, t in self._tensors())

    def with_payload(self, **tensors: torch.Tensor) -> "MemoryRecord":
        """A copy with additional payload entries (detached CPU clones)."""
        merged = dict(self.payload)
        for key, tensor in tensors.items():
            merged[key] = tensor.detach().clone().cpu()
        return MemoryRecord(
            sample_id=self.sample_id,
            patient_id=self.patient_id,
            study_id=self.study_id,
            source=self.source,
            source_stage=self.source_stage,
            x=self.x,
            target=self.target,
            valid_label_mask=self.valid_label_mask,
            split=self.split,
            payload=merged,
        )

    def to_state(self) -> dict:
        """Checkpointable representation (plain containers and CPU tensors)."""
        return {
            "sample_id": self.sample_id,
            "patient_id": self.patient_id,
            "study_id": self.study_id,
            "source": self.source,
            "source_stage": self.source_stage,
            "split": self.split,
            "x": self.x,
            "target": self.target,
            "valid_label_mask": self.valid_label_mask,
            "payload": dict(self.payload),
        }

    @classmethod
    def from_state(cls, state: Mapping[str, Any]) -> "MemoryRecord":
        return cls(
            sample_id=state["sample_id"],
            patient_id=state["patient_id"],
            study_id=state["study_id"],
            source=state["source"],
            source_stage=state["source_stage"],
            x=state["x"],
            target=state["target"],
            valid_label_mask=state["valid_label_mask"],
            split=state["split"],
            payload=dict(state.get("payload", {})),
        )


def records_from_batch(
    batch: SourceBatch,
    payload: Mapping[str, torch.Tensor] | None = None,
) -> tuple[MemoryRecord, ...]:
    """Split one :class:`SourceBatch` into per-sample records.

    ``payload`` maps a name to a batched tensor whose first dimension indexes
    the batch; it is sliced per sample. This is how a method hands
    encounter-time logits to the memory without the core knowing what they are.

    Every tensor is detached and moved to CPU here, so a caller can pass a
    batch that is still on the accelerator.
    """
    payload = dict(payload or {})
    n = batch.batch_size
    for key, tensor in payload.items():
        if tensor.shape[0] != n:
            raise MemoryRecordError(
                f"payload[{key!r}] has first dimension {tensor.shape[0]}, "
                f"expected the batch size {n}"
            )

    records = []
    for i in range(n):
        provenance = batch.provenance.sample(i)
        records.append(
            MemoryRecord(
                sample_id=provenance["sample_id"],
                patient_id=provenance["patient_id"],
                study_id=provenance["study_id"],
                source=provenance["source"],
                source_stage=provenance["source_stage"],
                split=provenance["split"],
                x=batch.x[i].detach().clone().cpu(),
                target=batch.target[i].detach().clone().cpu(),
                valid_label_mask=batch.valid_label_mask[i].detach().clone().cpu(),
                payload={
                    key: tensor[i].detach().clone().cpu()
                    for key, tensor in payload.items()
                },
            )
        )
    return tuple(records)


def assert_records_within_scope(
    spec, records: Sequence[MemoryRecord], *, what: str = "memory"
) -> None:
    """Every record's valid labels must lie inside its own recorded scope.

    A record carries the ``(source_stage, source)`` it was encoded under, so its
    legality is checkable from the record alone -- no caller-supplied stage
    string is involved, which is exactly what the retired implementation could
    not do.
    """
    for record in records:
        allowed = torch.zeros(spec.num_classes, dtype=torch.bool)
        indices = list(
            spec.supervised_class_indices(record.source_stage, record.source)
        )
        if indices:
            allowed[indices] = True
        width = record.num_global_classes
        illegal = record.valid_label_mask & ~allowed[:width]
        if bool(illegal.any()):
            bad = torch.nonzero(illegal).flatten().tolist()
            raise MemoryRecordError(
                f"{what}: record {record.sample_id!r} from "
                f"({record.source_stage!r}, {record.source!r}) has valid labels "
                f"for class(es) {bad}, outside its own supervision scope "
                f"{sorted(indices)}"
            )
