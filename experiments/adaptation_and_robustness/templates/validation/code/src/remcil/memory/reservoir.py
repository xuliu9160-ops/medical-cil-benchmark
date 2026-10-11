"""A fixed-total-capacity reservoir over stored samples.

Mechanism-free: this is a *sampling container*. It decides which records a
fixed budget retains and which records a draw returns. It has no opinion about
why a method keeps samples or what it does with them.

Two properties are the reason it lives in the core rather than being written
once per method:

**One budget for the whole stream.** Capacity is a total across every stage and
every source. The reservoir is never frozen: it keeps accepting writes at every
stage, so a record written at stage *t* competes for the same fixed budget as
records from stage 0. That is what "fixed total memory" means, and it is what
makes ER and DER++ comparable at equal budget.

**Eligibility is proved from the record, not asserted by the caller.** A draw
takes the current stage and returns only records whose own ``source_stage`` is
strictly earlier. Combined with the record contract (``split == "train"``), a
method cannot replay this stage's data or dev/test data even by accident. The
retired implementation checked a caller-supplied string instead, which proved
nothing.

**Draws are grouped by tensor rank.** A mixed-dimensional memory holds 2D and
3D records; they cannot be stacked into one tensor, so a draw returns one
stacked group per rank and the method forwards each group separately. The
retired implementation called ``torch.stack`` over the whole selection, which
would have raised the first time a memory held both ranks.

Determinism
-----------

Two independent generator families, neither of which touches the global RNG:

* ``reservoir_seed`` drives replacement decisions during writing;
* ``draw_seeds`` gives each named draw stream its own generator, so (for
  example) DER++'s dark and label draws are independent of each other and of
  the write stream.

Both are captured in ``state_dict`` so a resumed run continues the same
sequences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple

import torch

from remcil.data.batch import BatchProvenance
from remcil.memory.record import MemoryRecord, MemoryRecordError
from remcil.protocol import ProtocolSpec


class MemoryError_(RuntimeError):
    """Raised when a reservoir operation violates the memory contract."""


class DuplicateRecordError(MemoryError_):
    """The same ``sample_id`` entered the write stream more than once."""


class UnknownDrawStream(MemoryError_):
    """A draw was requested from a stream that was not declared."""


@dataclass(frozen=True)
class MemoryBatch:
    """One same-rank group of drawn records, stacked and ready to forward."""

    tensor_rank: int
    x: torch.Tensor
    target: torch.Tensor
    valid_label_mask: torch.Tensor
    provenance: BatchProvenance
    payload: Mapping[str, torch.Tensor]

    @property
    def batch_size(self) -> int:
        return int(self.x.shape[0])

    @property
    def num_global_classes(self) -> int:
        return int(self.target.shape[1])

    @property
    def num_valid_labels(self) -> int:
        return int(self.valid_label_mask.sum().item())


@dataclass(frozen=True)
class MemoryDraw:
    """The result of one draw: zero or more rank-grouped batches."""

    stream: str
    groups: Tuple[MemoryBatch, ...]

    def __iter__(self):
        return iter(self.groups)

    def __len__(self) -> int:
        return len(self.groups)

    @property
    def is_empty(self) -> bool:
        return len(self.groups) == 0

    @property
    def num_records(self) -> int:
        return sum(g.batch_size for g in self.groups)

    @property
    def ranks(self) -> Tuple[int, ...]:
        return tuple(g.tensor_rank for g in self.groups)

    def group(self, tensor_rank: int) -> MemoryBatch:
        for g in self.groups:
            if g.tensor_rank == tensor_rank:
                return g
        raise KeyError(f"draw has no group of rank {tensor_rank}")


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise MemoryError_(f"{name} must be a non-negative int, got {value!r}")
    return value


def _stack_group(records: Sequence[MemoryRecord], stream: str) -> MemoryBatch:
    payload_keys = set(records[0].payload)
    for record in records[1:]:
        if set(record.payload) != payload_keys:
            raise MemoryError_(
                f"draw {stream!r}: records in one rank group carry different "
                f"payload keys ({sorted(payload_keys)} vs "
                f"{sorted(record.payload)})"
            )
    return MemoryBatch(
        tensor_rank=records[0].tensor_rank,
        x=torch.stack([r.x for r in records]),
        target=torch.stack([r.target for r in records]),
        valid_label_mask=torch.stack([r.valid_label_mask for r in records]),
        provenance=BatchProvenance(
            sample_id=tuple(r.sample_id for r in records),
            patient_id=tuple(r.patient_id for r in records),
            study_id=tuple(r.study_id for r in records),
            source=tuple(r.source for r in records),
            source_stage=tuple(r.source_stage for r in records),
            split=tuple(r.split for r in records),
        ),
        payload={
            key: torch.stack([r.payload[key] for r in records])
            for key in sorted(payload_keys)
        },
    )


class ReservoirMemory:
    """Textbook reservoir sampling over storage units, with a fixed total budget.

    ``capacity == 0`` is legal and makes every draw empty, which is how a
    memory-based method degenerates to the control condition.
    """

    def __init__(
        self,
        capacity: int,
        reservoir_seed: int,
        draw_seeds: Mapping[str, int],
    ):
        _positive_int(capacity, "capacity")
        _positive_int(reservoir_seed, "reservoir_seed")
        if not draw_seeds:
            raise MemoryError_("at least one named draw stream must be declared")
        for name, seed in draw_seeds.items():
            if not isinstance(name, str) or name == "":
                raise MemoryError_("draw stream names must be non-empty strings")
            _positive_int(seed, f"draw_seeds[{name!r}]")

        self._capacity = capacity
        self._reservoir_seed = reservoir_seed
        self._draw_seeds = dict(draw_seeds)

        self._reservoir_gen = torch.Generator()
        self._reservoir_gen.manual_seed(reservoir_seed)
        self._draw_gens = {}
        for name, seed in self._draw_seeds.items():
            gen = torch.Generator()
            gen.manual_seed(seed)
            self._draw_gens[name] = gen

        self._records: List[MemoryRecord] = []
        self._seen_ids: set = set()
        self._n_seen = 0

    # -- properties -------------------------------------------------------
    @property
    def capacity(self) -> int:
        return self._capacity

    @property
    def occupancy(self) -> int:
        return len(self._records)

    @property
    def n_seen(self) -> int:
        """Storage units the write stream has observed, stored or not."""
        return self._n_seen

    @property
    def draw_streams(self) -> Tuple[str, ...]:
        return tuple(sorted(self._draw_seeds))

    @property
    def sample_ids(self) -> Tuple[Any, ...]:
        return tuple(r.sample_id for r in self._records)

    def stage_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for record in self._records:
            counts[record.source_stage] = counts.get(record.source_stage, 0) + 1
        return counts

    def source_counts(self) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for record in self._records:
            counts[record.source] = counts.get(record.source, 0) + 1
        return counts

    def tensor_payload_bytes(self) -> int:
        """Raw stored tensor bytes (not a serialized file size)."""
        return sum(r.tensor_bytes() for r in self._records)

    # -- writing ----------------------------------------------------------
    def observe(self, record: MemoryRecord) -> bool:
        """Run one reservoir step. Returns whether the record was retained.

        Every storage unit enters the stream exactly once; a duplicate id is
        rejected because it would break uniformity over storage units.
        """
        if not isinstance(record, MemoryRecord):
            raise MemoryError_(f"expected a MemoryRecord, got {type(record).__name__}")
        if record.sample_id in self._seen_ids:
            raise DuplicateRecordError(
                f"sample_id {record.sample_id!r} entered the write stream twice"
            )
        self._seen_ids.add(record.sample_id)

        if self._capacity == 0:
            # observe the stream, store nothing, consume no reservoir RNG
            self._n_seen += 1
            return False

        if self._n_seen < self._capacity:
            self._records.append(record)
            self._n_seen += 1
            return True

        # textbook reservoir: `high` is exclusive, hence n_seen + 1. Do not
        # reproduce the off-by-one in the agem reference implementation.
        j = int(
            torch.randint(
                0, self._n_seen + 1, (1,), generator=self._reservoir_gen
            ).item()
        )
        self._n_seen += 1
        if j < self._capacity:
            self._records[j] = record
            return True
        return False

    def has_observed(self, sample_id: Any) -> bool:
        """Whether this ``sample_id`` has already entered the write stream.

        A memory-based method sees each training sample once per epoch, but a
        reservoir is uniform over *storage units*, so a unit must enter the
        stream exactly once -- at its first encounter. Every such method needs
        this query, so it lives here rather than being re-derived (differently)
        per branch.
        """
        return sample_id in self._seen_ids

    def observe_if_new(self, record: MemoryRecord) -> bool:
        """:meth:`observe` the record unless its id is already in the stream.

        Returns whether the record was retained. A previously observed id is
        skipped silently, which is the "write each unit once, whenever it is
        first seen" policy; :meth:`observe` still raises on a duplicate, so a
        method that believes it never re-sees a sample keeps that check.
        """
        if self.has_observed(record.sample_id):
            return False
        return self.observe(record)

    def observe_all(self, records: Iterable[MemoryRecord]) -> int:
        return sum(1 for record in records if self.observe(record))

    def observe_all_new(self, records: Iterable[MemoryRecord]) -> int:
        """:meth:`observe_if_new` over an iterable; returns the retained count."""
        return sum(1 for record in records if self.observe_if_new(record))

    # -- reading ----------------------------------------------------------
    def eligible_indices(
        self, spec: ProtocolSpec, current_stage: str
    ) -> Tuple[int, ...]:
        """Indices of records whose ``source_stage`` is strictly before now."""
        limit = spec.stage_index(current_stage)
        eligible = []
        for i, record in enumerate(self._records):
            if record.source_stage not in spec.stage_names:
                raise MemoryRecordError(
                    f"record {record.sample_id!r} declares stage "
                    f"{record.source_stage!r}, which is not in this protocol"
                )
            if spec.stage_index(record.source_stage) < limit:
                eligible.append(i)
        return tuple(eligible)

    def eligible_count(self, spec: ProtocolSpec, current_stage: str) -> int:
        return len(self.eligible_indices(spec, current_stage))

    def draw(
        self,
        stream: str,
        size: int,
        *,
        spec: ProtocolSpec,
        current_stage: str,
    ) -> MemoryDraw:
        """Draw up to ``size`` eligible records, grouped by tensor rank.

        Selection is uniform without replacement over the eligible records. If
        the whole eligible set is requested the draw is deterministic and
        consumes no RNG, so an "always replay everything" configuration is
        reproducible without burning a generator.
        """
        if stream not in self._draw_gens:
            raise UnknownDrawStream(
                f"unknown draw stream {stream!r}; declared: {self.draw_streams}"
            )
        _positive_int(size, "size")

        eligible = self.eligible_indices(spec, current_stage)
        take = min(size, len(eligible))
        if take == 0:
            return MemoryDraw(stream=stream, groups=())

        if take == len(eligible):
            chosen = list(eligible)
        else:
            perm = torch.randperm(len(eligible), generator=self._draw_gens[stream])
            chosen = [eligible[i] for i in perm[:take].tolist()]

        by_rank: Dict[int, List[MemoryRecord]] = {}
        for index in chosen:
            record = self._records[index]
            by_rank.setdefault(record.tensor_rank, []).append(record)

        groups = tuple(_stack_group(by_rank[rank], stream) for rank in sorted(by_rank))
        return MemoryDraw(stream=stream, groups=groups)

    # -- serialization ----------------------------------------------------
    def draw_state_dict(self) -> dict:
        """Small sampling state, independent of reservoir membership changes."""
        return {"draw_gen_states": {
            name: gen.get_state().clone()
            for name, gen in sorted(self._draw_gens.items())
        }}

    def state_dict(self, *, include_draw_state: bool = True) -> dict:
        """Checkpointable state; optionally split out per-draw RNG state."""
        return {
            "capacity": self._capacity,
            "reservoir_seed": self._reservoir_seed,
            "draw_seeds": dict(self._draw_seeds),
            "reservoir_gen_state": self._reservoir_gen.get_state().clone(),
            **(self.draw_state_dict() if include_draw_state else {}),
            "n_seen": self._n_seen,
            "seen_ids": sorted(self._seen_ids),
            "records": [r.to_state() for r in self._records],
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """Restore state produced by :meth:`state_dict`.

        The capacity and every seed must match the reconstructed memory: a
        resumed run that silently changed its budget or its sampling seeds
        would be a different experiment.
        """
        if state["capacity"] != self._capacity:
            raise MemoryError_(
                f"memory state capacity {state['capacity']} does not match the "
                f"reconstructed capacity {self._capacity}"
            )
        if state["reservoir_seed"] != self._reservoir_seed:
            raise MemoryError_("memory state reservoir_seed does not match")
        if dict(state["draw_seeds"]) != self._draw_seeds:
            raise MemoryError_("memory state draw_seeds do not match")

        self._reservoir_gen.set_state(
            state["reservoir_gen_state"].to(dtype=torch.uint8, device="cpu")
        )
        for name, gen_state in state["draw_gen_states"].items():
            if name not in self._draw_gens:
                raise MemoryError_(f"memory state has unknown draw stream {name!r}")
            self._draw_gens[name].set_state(
                gen_state.to(dtype=torch.uint8, device="cpu")
            )
        self._n_seen = int(state["n_seen"])
        self._seen_ids = set(state["seen_ids"])
        self._records = [MemoryRecord.from_state(s) for s in state["records"]]
        if len(self._records) > self._capacity:
            raise MemoryError_(
                f"memory state holds {len(self._records)} records but capacity "
                f"is {self._capacity}"
            )

    def describe(self) -> dict:
        """JSON-compatible summary for a run report."""
        return {
            "capacity": self._capacity,
            "occupancy": self.occupancy,
            "n_seen": self._n_seen,
            "stage_counts": self.stage_counts(),
            "source_counts": self.source_counts(),
            "tensor_payload_bytes": self.tensor_payload_bytes(),
            "draw_streams": list(self.draw_streams),
        }
