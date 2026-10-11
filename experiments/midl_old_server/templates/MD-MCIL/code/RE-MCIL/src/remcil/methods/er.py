"""ER: experience replay with a fixed total memory.

At every step the objective is the shared current-task loss plus a replay term
computed on samples drawn from earlier stages:

    L = L_current + beta * L_replay

``L_current`` is untouched (``docs/core/training_contract.md`` §1). ``L_replay``
is a masked BCE over the whole draw, pooled by valid-label count across tensor
ranks -- which is *algebraically* the single loss canonical ER computes over the
concatenation of its replay batch (see ``remcil/losses/pooled.py``). Because we
cannot concatenate a 2D group with a 3D one, the pooling is how the value is
reproduced, not a weighting we chose.

What ER contributes, and what it inherits
-----------------------------------------

Almost everything that made the retired ER hard to trust now lives in the core
and is shared with DER++, so ER itself is small:

* the reservoir, its fixed **total** budget across all stages and sources, and
  the textbook replacement rule -- ``remcil/memory/``;
* eligibility (``source_stage`` strictly earlier than now) and the
  train-split-only guarantee, both proved from the stored records rather than
  from a caller argument;
* rank-grouped draws, so a mixed-dimensional memory can be replayed at all;
* moving a replayed group to the model's device *as a unit*, payload included;
* writing each storage unit exactly once, at its first encounter.

ER's own decisions are exactly three: **when** to write (every step, so the
memory is online), **what** the replay term is (the pooled masked BCE above),
and **how strongly** it enters the objective (``beta``).

Why online rather than at a stage boundary
------------------------------------------

Canonical ER writes as samples are seen. The retired implementation built its
buffer once, at the stage boundary, and froze it -- which is why its audit
concluded it had to be reported as "ER (stage-boundary)". Here the memory is
written in ``post_step`` on every step and never frozen, and the core's
eligibility filter keeps this stage's freshly written records out of this
stage's own draws. So the online property is recovered without any risk of
replaying current-stage data, and the method can be reported as plain **ER**.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from remcil.data.batch import prefix_slice_labels
from remcil.losses.pooled import pooled_masked_bce
from remcil.memory import (
    ReservoirMemory,
    assert_records_within_scope,
    records_from_batch,
)
from remcil.training.device import to_model
from remcil.training.method import MethodAdapter

METHOD_NAME = "er"
CONFIG_SCHEMA_VERSION = 1

_CONFIG_KEYS = frozenset({"schema_version", "method", "method_hyperparameters"})
_HYPERPARAMETERS = frozenset(
    {
        "capacity",
        "replay_batch_size",
        "replay_weight",
        "reservoir_seed",
        "replay_sample_seed",
    }
)

#: the single named draw stream ER uses
REPLAY_STREAM = "replay"


class ERConfigError(ValueError):
    """Raised when an ER config file is malformed."""


@dataclass(frozen=True)
class ERConfig:
    """ER's hyperparameters.

    ``capacity`` is a **total** number of stored records across every stage and
    both sources, which is how the continual-learning literature has always
    counted a replay budget. Note the asymmetry a mixed-dimensional memory
    introduces and that the run report makes visible: at the frozen
    architecture one 3D record costs about 28x one 2D record in bytes, so a
    record budget is not a byte budget (see ``docs/DESIGN_DECISIONS.md`` D-F4).

    ``replay_batch_size`` is the number of records drawn per step, independent
    of the current batch size -- the same role mammoth's ``--minibatch_size``
    plays.
    """

    capacity: int
    replay_batch_size: int
    replay_weight: float = 1.0
    reservoir_seed: int = 0
    replay_sample_seed: int = 1
    method: str = METHOD_NAME
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in ("capacity", "replay_batch_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ERConfigError(f"{name} must be a non-negative int, got {value!r}")
        for name in ("reservoir_seed", "replay_sample_seed"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ERConfigError(f"{name} must be a non-negative int, got {value!r}")
        if isinstance(self.replay_weight, bool) or not isinstance(
            self.replay_weight, (int, float)
        ):
            raise ERConfigError("replay_weight must be a number")
        if self.replay_weight < 0:
            raise ERConfigError(
                f"replay_weight must be >= 0, got {self.replay_weight!r}"
            )
        if self.capacity > 0 and self.replay_batch_size == 0:
            raise ERConfigError(
                "a non-empty memory with replay_batch_size = 0 would store "
                "records and never use them; set capacity = 0 to disable replay"
            )

    @property
    def is_degenerate(self) -> bool:
        """Whether this configuration makes ER exactly the control condition."""
        return self.capacity == 0 or self.replay_weight == 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ERConfig":
        if not isinstance(data, Mapping):
            raise ERConfigError("config must be a JSON object")
        extra = set(data) - _CONFIG_KEYS
        if extra:
            raise ERConfigError(f"unknown config field(s): {sorted(extra)}")
        for required in sorted(_CONFIG_KEYS):
            if required not in data:
                raise ERConfigError(f"config is missing {required!r}")
        if data["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise ERConfigError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"supported: {CONFIG_SCHEMA_VERSION}"
            )
        if data["method"] != METHOD_NAME:
            raise ERConfigError(
                f"expected method {METHOD_NAME!r}, got {data['method']!r}"
            )
        hyper = data["method_hyperparameters"]
        if not isinstance(hyper, Mapping):
            raise ERConfigError("'method_hyperparameters' must be a JSON object")
        unknown = set(hyper) - _HYPERPARAMETERS
        if unknown:
            raise ERConfigError(f"unknown hyperparameter(s): {sorted(unknown)}")
        for required in ("capacity", "replay_batch_size"):
            if required not in hyper:
                raise ERConfigError(f"hyperparameters are missing {required!r}")
        return cls(**hyper)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ERConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def hyperparameters(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "replay_batch_size": self.replay_batch_size,
            "replay_weight": float(self.replay_weight),
            "reservoir_seed": self.reservoir_seed,
            "replay_sample_seed": self.replay_sample_seed,
        }


class ER(MethodAdapter):
    """Experience replay over the shared fixed-total-budget reservoir."""

    name = METHOD_NAME

    def __init__(self, config: ERConfig, *, memory: Optional[ReservoirMemory] = None):
        if not isinstance(config, ERConfig):
            raise ERConfigError(
                f"config must be an ERConfig, got {type(config).__name__}"
            )
        self.config = config
        self.memory = (
            memory
            if memory is not None
            else ReservoirMemory(
                config.capacity,
                reservoir_seed=config.reservoir_seed,
                draw_seeds={REPLAY_STREAM: config.replay_sample_seed},
            )
        )
        self._spec = None
        self._stage: Optional[str] = None
        # per-stage accounting for the run report
        self.stats: Dict[str, Any] = {
            "replay_steps": 0,
            "steps_without_replay": 0,
            "replayed_records": 0,
            "written_records": 0,
        }

    # -- lifecycle --------------------------------------------------------
    def on_stage_start(self, ctx) -> None:
        self._spec = ctx.spec
        self._stage = ctx.stage

    def on_stage_end(self, ctx) -> None:
        # the memory persists across stages; nothing to tear down
        pass

    # -- the replay term --------------------------------------------------
    def extra_loss(self, model, current) -> Optional[torch.Tensor]:
        if self._spec is None or self._stage is None:
            raise ERConfigError(
                "ER.extra_loss was called before on_stage_start; the runner "
                "always calls it first"
            )
        if self.config.replay_weight == 0.0:
            self.stats["steps_without_replay"] += 1
            return None

        draw = self.memory.draw(
            REPLAY_STREAM,
            self.config.replay_batch_size,
            spec=self._spec,
            current_stage=self._stage,
        )
        if draw.is_empty:
            self.stats["steps_without_replay"] += 1
            return None

        # move the whole draw -- images, labels, masks -- as a unit
        draw = to_model(model, draw)

        groups = []
        for group in draw:
            logits = model(group.x)
            target, mask = prefix_slice_labels(
                group.target, group.valid_label_mask, int(logits.shape[1])
            )
            groups.append((logits, target, mask))

        pooled = pooled_masked_bce(groups)
        if pooled.is_empty:
            # every replayed record happened to carry no valid label
            self.stats["steps_without_replay"] += 1
            return None

        self.stats["replay_steps"] += 1
        self.stats["replayed_records"] += draw.num_records
        return self.config.replay_weight * pooled.total

    # -- writing ----------------------------------------------------------
    def post_step(self, model, current) -> None:
        """Write this step's current-stage samples, once per storage unit.

        Runs after ``optimizer.step()``. The records are only *eligible* from the
        next stage onward, so writing here cannot leak current-stage data into
        this stage's replay.
        """
        if self.config.capacity == 0:
            return
        for _source, batch in current.batch:
            records = records_from_batch(batch)
            if self._spec is not None:
                assert_records_within_scope(self._spec, records, what="ER memory")
            self.stats["written_records"] += self.memory.observe_all_new(records)

    # -- resume -----------------------------------------------------------
    def state_version(self) -> int:
        """The memory's own count of what it has observed.

        Unlike EWC's and MAS's state, a replay buffer really does change every
        step, so this does not save a write: the buffer is serialized once per
        epoch either way. What it does is take it *out of the resume
        checkpoint's payload*, so a single ``torch.save`` of model + optimizer +
        buffer becomes two smaller ones. At the frozen architecture with
        ``capacity = 500`` that is one ~3.9 GB save replaced by ~1.07 GB and
        ~2.8 GB (D-D10).

        It also puts the buffer on disk as a file of its own, which is the
        honest way to see what the record budget (D-F4) costs in 3D: 500 records
        is 1.46 GB half-and-half and 2.81 GB all-3D.

        ``n_seen`` is the right counter because it advances exactly when the
        memory takes a record and not otherwise -- a step whose samples were all
        seen before leaves both the count and the buffer untouched.
        """
        return self.memory.n_seen

    def state_dict(self) -> Optional[Dict[str, Any]]:
        return {"memory": self.memory.state_dict(), "stats": dict(self.stats)}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        if "memory" not in state:
            raise ERConfigError("ER method state carries no memory")
        self.memory.load_state_dict(state["memory"])
        self.stats.update(state.get("stats", {}))

    # -- provenance -------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        described = super().describe()
        described["uses_replay"] = True
        described["uses_current_data_only"] = False
        described["hyperparameters"] = self.config.hyperparameters()
        described["objective"] = "L_current + replay_weight * L_replay"
        described["replay_loss"] = (
            "masked BCE over the whole draw, pooled by valid-label count across "
            "tensor ranks (algebraically a masked BCE over the concatenation)"
        )
        described["write_policy"] = "online: every step, once per storage unit"
        described["budget"] = "records (not bytes); see DESIGN_DECISIONS D-F4"
        described["memory"] = self.memory.describe()
        described["stats"] = dict(self.stats)
        return described
