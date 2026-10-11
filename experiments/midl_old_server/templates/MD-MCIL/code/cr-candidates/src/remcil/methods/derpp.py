"""DER++: dark experience replay with encounter-time logits.

The original objective is purely additive
(``third_party/reference_repos/mammoth/models/derpp.py``)::

    loss  = self.loss(outputs, labels)                            # current
    loss += alpha * F.mse_loss(net(buf_inputs), buf_logits)       # dark
    loss += beta  * self.loss(net(buf_inputs2), buf_labels2)      # label

with **two independent draws** and, decisively, ``logits=outputs.data`` written
by ``add_data`` *after* ``opt.step()``. Those stored logits are the raw
pre-update outputs of the forward that already happened when the sample was
first encountered -- not a recomputation from a later model.

The retired implementation got both of those wrong: it recomputed every stored
logit from the stage-final model and it folded ``beta`` into a normalized
weight. Its audit therefore ruled that it could only be archived as
``DER++-CF`` and never reported as DER++. This implementation restores both.

How encounter-time capture works here
-------------------------------------

The shared engine already produces the per-source logits of the current step's
forwards and exposes them, graph-attached, on ``CurrentTaskLoss``. So DER++
needs **no extra forward** to capture them: it reads
``current.source_logits(source)``, detaches, and writes the memory in
``post_step`` -- which the engine calls after ``optimizer.step()``. The core has
a test asserting those logits are bitwise the pre-update values even when read
inside ``post_step``, which is the property this whole method rests on.

Padding and the logit mask
--------------------------

A record stored at stage *t* has logits of width ``cumulative_head_size(t)``, so
records from different stages have different widths and cannot be stacked. They
are therefore stored **padded to the global class count**, with
``logit_valid_mask`` marking the positions that were real at storage time. The
dark term compares only masked positions inside the live head's width, so a row
that did not exist when the sample was stored is never a target. That is what
``logit_valid_mask`` is for, and it is why it is not the all-true placeholder
the retired implementation carried.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple, Union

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

METHOD_NAME = "derpp"
CONFIG_SCHEMA_VERSION = 1

_CONFIG_KEYS = frozenset({"schema_version", "method", "method_hyperparameters"})
_HYPERPARAMETERS = frozenset(
    {
        "capacity",
        "replay_batch_size",
        "alpha",
        "beta",
        "reservoir_seed",
        "dark_sample_seed",
        "label_sample_seed",
    }
)

#: the two independent draw streams, matching the reference implementation
DARK_STREAM = "dark"
LABEL_STREAM = "label"

#: payload keys used for the stored encounter-time logits
STORED_LOGITS = "stored_logits"
LOGIT_VALID_MASK = "logit_valid_mask"


class DERPPConfigError(ValueError):
    """Raised when a DER++ config file is malformed."""


def masked_mse(
    predicted: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Mean squared error over masked positions only.

    ``sum(mask * (predicted - target)^2) / sum(mask)``. This is the masked
    analogue of the reference implementation's ``F.mse_loss(..)``, which is a
    mean over all elements; here the mean is over the elements that existed when
    the logits were stored. A tensor with no valid position fails fast rather
    than returning zero, exactly like the shared masked BCE.
    """
    if predicted.shape != target.shape or predicted.shape != mask.shape:
        raise DERPPConfigError(
            "masked_mse shape mismatch: "
            f"predicted {tuple(predicted.shape)}, target {tuple(target.shape)}, "
            f"mask {tuple(mask.shape)}"
        )
    if mask.dtype != torch.bool:
        raise DERPPConfigError(f"mask must be torch.bool, got {mask.dtype}")
    num_valid = int(mask.sum().item())
    if num_valid == 0:
        raise DERPPConfigError("masked_mse received no valid positions")
    squared = (predicted - target).pow(2)
    return (squared * mask.to(dtype=squared.dtype)).sum() / float(num_valid)


def pooled_masked_mse(
    groups: Sequence[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
) -> Tuple[Optional[torch.Tensor], int]:
    """Masked MSE over several rank groups, pooled by valid-position count.

    Same identity as the shared pooled masked BCE: pooling by count reproduces
    the value a single MSE over the concatenation would have, which is what the
    reference implementation computes.
    """
    numerator: Optional[torch.Tensor] = None
    total = 0
    for predicted, target, mask in groups:
        num_valid = int(mask.sum().item())
        if num_valid == 0:
            continue
        loss = masked_mse(predicted, target, mask) * float(num_valid)
        numerator = loss if numerator is None else numerator + loss
        total += num_valid
    if numerator is None:
        return None, 0
    return numerator / float(total), total


@dataclass(frozen=True)
class DERPPConfig:
    """DER++'s hyperparameters.

    ``alpha`` weights the dark (stored-logit) term and ``beta`` the label term,
    exactly as in the reference implementation. ``dark_sample_seed`` and
    ``label_sample_seed`` drive two independent draw streams.

    Setting ``alpha = 0`` makes DER++ reduce to ER at the same budget and the
    same ``beta``: no dark term is computed and no logits are even stored, so the
    stored records are byte-identical to ER's. Sharing ER's replay seed as
    ``label_sample_seed`` then makes the two runs identical, which is what makes
    the dark-replay ablation measure the dark term alone.
    """

    capacity: int
    replay_batch_size: int
    alpha: float = 1.0
    beta: float = 1.0
    reservoir_seed: int = 0
    dark_sample_seed: int = 1
    label_sample_seed: int = 2
    method: str = METHOD_NAME
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        for name in (
            "capacity",
            "replay_batch_size",
            "reservoir_seed",
            "dark_sample_seed",
            "label_sample_seed",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise DERPPConfigError(
                    f"{name} must be a non-negative int, got {value!r}"
                )
        for name in ("alpha", "beta"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise DERPPConfigError(f"{name} must be a number")
            if value < 0:
                raise DERPPConfigError(f"{name} must be >= 0, got {value!r}")
        if self.capacity > 0 and self.replay_batch_size == 0:
            raise DERPPConfigError(
                "a non-empty memory with replay_batch_size = 0 would store "
                "records and never use them; set capacity = 0 to disable replay"
            )
        if self.dark_sample_seed == self.label_sample_seed and self.alpha > 0:
            raise DERPPConfigError(
                "the dark and label draws must be independent; give them "
                "different seeds (the reference implementation draws twice from "
                "the buffer with independent randomness)"
            )

    @property
    def stores_logits(self) -> bool:
        """Whether the dark term is active, so logits need storing at all."""
        return self.alpha > 0 and self.capacity > 0

    @property
    def is_degenerate(self) -> bool:
        """Whether this configuration makes DER++ the control condition."""
        return self.capacity == 0 or (self.alpha == 0.0 and self.beta == 0.0)

    @property
    def reduces_to_er(self) -> bool:
        """Whether this configuration is ER (no dark term, active label term)."""
        return self.alpha == 0.0 and self.beta > 0.0 and self.capacity > 0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "DERPPConfig":
        if not isinstance(data, Mapping):
            raise DERPPConfigError("config must be a JSON object")
        extra = set(data) - _CONFIG_KEYS
        if extra:
            raise DERPPConfigError(f"unknown config field(s): {sorted(extra)}")
        for required in sorted(_CONFIG_KEYS):
            if required not in data:
                raise DERPPConfigError(f"config is missing {required!r}")
        if data["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise DERPPConfigError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"supported: {CONFIG_SCHEMA_VERSION}"
            )
        if data["method"] != METHOD_NAME:
            raise DERPPConfigError(
                f"expected method {METHOD_NAME!r}, got {data['method']!r}"
            )
        hyper = data["method_hyperparameters"]
        if not isinstance(hyper, Mapping):
            raise DERPPConfigError("'method_hyperparameters' must be a JSON object")
        unknown = set(hyper) - _HYPERPARAMETERS
        if unknown:
            raise DERPPConfigError(f"unknown hyperparameter(s): {sorted(unknown)}")
        for required in ("capacity", "replay_batch_size", "alpha", "beta"):
            if required not in hyper:
                raise DERPPConfigError(f"hyperparameters are missing {required!r}")
        return cls(**hyper)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "DERPPConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def hyperparameters(self) -> Dict[str, Any]:
        return {
            "capacity": self.capacity,
            "replay_batch_size": self.replay_batch_size,
            "alpha": float(self.alpha),
            "beta": float(self.beta),
            "reservoir_seed": self.reservoir_seed,
            "dark_sample_seed": self.dark_sample_seed,
            "label_sample_seed": self.label_sample_seed,
        }


class DERPP(MethodAdapter):
    """Dark experience replay ++ with encounter-time, pre-update logits."""

    name = METHOD_NAME

    def __init__(
        self, config: DERPPConfig, *, memory: Optional[ReservoirMemory] = None
    ):
        if not isinstance(config, DERPPConfig):
            raise DERPPConfigError(
                f"config must be a DERPPConfig, got {type(config).__name__}"
            )
        self.config = config
        self.memory = (
            memory
            if memory is not None
            else ReservoirMemory(
                config.capacity,
                reservoir_seed=config.reservoir_seed,
                draw_seeds={
                    DARK_STREAM: config.dark_sample_seed,
                    LABEL_STREAM: config.label_sample_seed,
                },
            )
        )
        self._spec = None
        self._stage: Optional[str] = None
        self.stats: Dict[str, Any] = {
            "dark_steps": 0,
            "label_steps": 0,
            "steps_without_replay": 0,
            "dark_records": 0,
            "label_records": 0,
            "written_records": 0,
            "stored_logit_records": 0,
        }

    # -- lifecycle --------------------------------------------------------
    def on_stage_start(self, ctx) -> None:
        self._spec = ctx.spec
        self._stage = ctx.stage

    # -- the two replay terms ---------------------------------------------
    def _forward_groups(self, model, draw):
        """Forward each rank group of a draw; returns (group, logits) pairs."""
        draw = to_model(model, draw)
        counts=self.stats.setdefault("replay_source_exposures",{})
        for group in draw:
            for source in group.provenance.source: counts[source]=counts.get(source,0)+1
        return [(group, model(group.x)) for group in draw], draw

    def extra_loss(self, model, current) -> Optional[torch.Tensor]:
        if self._spec is None or self._stage is None:
            raise DERPPConfigError(
                "DERPP.extra_loss was called before on_stage_start; the runner "
                "always calls it first"
            )
        config = self.config
        total: Optional[torch.Tensor] = None
        used_any = False

        # --- dark term: raw-logit MSE against the stored encounter-time logits
        if config.alpha > 0:
            draw = self.memory.draw(
                DARK_STREAM,
                config.replay_batch_size,
                spec=self._spec,
                current_stage=self._stage,
            )
            if not draw.is_empty:
                pairs, draw = self._forward_groups(model, draw)
                groups = []
                for group, logits in pairs:
                    width = int(logits.shape[1])
                    stored = group.payload.get(STORED_LOGITS)
                    valid = group.payload.get(LOGIT_VALID_MASK)
                    if stored is None or valid is None:
                        raise DERPPConfigError(
                            "a replayed record carries no stored logits; the "
                            "memory was written by a run with alpha = 0"
                        )
                    groups.append((logits, stored[:, :width], valid[:, :width]))
                dark, num_valid = pooled_masked_mse(groups)
                if dark is not None:
                    total = config.alpha * dark
                    used_any = True
                    self.stats["dark_steps"] += 1
                    self.stats["dark_records"] += draw.num_records

        # --- label term: masked BCE on the stored ground-truth labels
        if config.beta > 0:
            draw = self.memory.draw(
                LABEL_STREAM,
                config.replay_batch_size,
                spec=self._spec,
                current_stage=self._stage,
            )
            if not draw.is_empty:
                pairs, draw = self._forward_groups(model, draw)
                groups = []
                for group, logits in pairs:
                    target, mask = prefix_slice_labels(
                        group.target, group.valid_label_mask, int(logits.shape[1])
                    )
                    groups.append((logits, target, mask))
                pooled = pooled_masked_bce(groups)
                if not pooled.is_empty:
                    term = config.beta * pooled.total
                    total = term if total is None else total + term
                    used_any = True
                    self.stats["label_steps"] += 1
                    self.stats["label_records"] += draw.num_records

        if not used_any:
            self.stats["steps_without_replay"] += 1
        return total

    # -- writing ----------------------------------------------------------
    def post_step(self, model, current) -> None:
        """Write this step's samples with their encounter-time logits.

        Called by the engine **after** ``optimizer.step()``, while
        ``current.source_logits(source)`` still holds the pre-update outputs of
        this step's forwards. Nothing is recomputed: the values stored are the
        ones the model produced when it first saw the sample.
        """
        config = self.config
        if config.capacity == 0:
            return

        num_global = self._spec.num_classes if self._spec is not None else None
        for source, batch in current.batch:
            payload = None
            if config.stores_logits:
                logits = current.source_logits(source).detach()
                width = int(logits.shape[1])
                if num_global is None:
                    num_global = width
                padded = logits.new_zeros((logits.shape[0], num_global))
                padded[:, :width] = logits
                valid = torch.zeros(
                    (logits.shape[0], num_global),
                    dtype=torch.bool,
                    device=logits.device,
                )
                if self._spec.supervision_policy == "source_first_open":
                    from remcil.compensation.visibility import visible_indices
                    valid[:, list(visible_indices(self._spec, self._stage, source))] = True
                else:
                    valid[:, :width] = True
                payload = {STORED_LOGITS: padded, LOGIT_VALID_MASK: valid}

            records = records_from_batch(batch, payload)
            if self._spec is not None:
                assert_records_within_scope(self._spec, records, what="DER++ memory")
            retained = self.memory.observe_all_new(records)
            self.stats["written_records"] += retained
            if payload is not None:
                self.stats["stored_logit_records"] += retained

    # -- resume -----------------------------------------------------------
    def state_version(self) -> int:
        """Reservoir contents change on first encounters; draw RNG is separate."""
        return self.memory.n_seen

    def checkpoint_state_dict(self):
        return {"memory": self.memory.state_dict(include_draw_state=False)}

    def checkpoint_runtime_state_dict(self):
        return {"memory": self.memory.draw_state_dict(), "stats": dict(self.stats)}

    def state_dict(self) -> Optional[Dict[str, Any]]:
        return {"memory": self.memory.state_dict(), "stats": dict(self.stats)}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        if "memory" not in state:
            raise DERPPConfigError("DER++ method state carries no memory")
        self.memory.load_state_dict(state["memory"])
        self.stats.update(state.get("stats", {}))

    # -- provenance -------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        described = super().describe()
        described["uses_replay"] = True
        described["uses_stored_logits"] = self.config.stores_logits
        described["uses_current_data_only"] = False
        described["hyperparameters"] = self.config.hyperparameters()
        described["objective"] = "L_current + alpha * L_dark + beta * L_label"
        described["logit_provenance"] = (
            "encounter-time, pre-update: the raw logits of the forward that "
            "already happened for the sample, captured before optimizer.step() "
            "and written to the memory after it"
        )
        described["dark_loss"] = (
            "raw-logit MSE over positions that existed when the record was "
            "stored (logit_valid_mask), pooled across tensor ranks"
        )
        described["draw_streams"] = "two independent draws (dark, label)"
        described["reduces_to_er_at_alpha_zero"] = self.config.reduces_to_er
        described["memory"] = self.memory.describe()
        described["stats"] = dict(self.stats)
        return described
