"""Parameter anchors, per-parameter importance, and the quadratic penalty.

Mechanism-free storage and assembly, shared by every importance-regularized
method. What this module provides:

* an **anchor**: a frozen copy of every named parameter at the end of a stage;
* an **importance** map: one non-negative tensor per parameter, same shapes;
* a **multi-entry container** holding one ``(anchor, importance)`` pair per
  stage, canonically on CPU so it checkpoints as-is;
* the **penalty assembly**, including the cumulative-head growth rule.

What this module deliberately does *not* provide: the estimators. EWC's
per-example empirical diagonal Fisher and MAS's output-sensitivity Omega are
different quantities computed from different passes, and they belong to their
method branches. The container only records which estimator produced a map, as
a string, so a run report can state it.

Why it is shared
----------------

The retired implementation had two near-identical state modules, one per
method, and they had already drifted apart in how they handled the head. Both
methods need exactly the same three non-obvious things:

1. **Head growth.** After an expansion the live head parameter is wider than
   the anchor. Only the anchor's prefix rows exist in both, so the penalty is
   evaluated on ``p[:c_old]``. New rows are therefore unpenalized, which is the
   correct reading of "there is no previous value to stay close to" -- and it is
   equivalent to, but cheaper and clearer than, padding the importance with
   zeros.
2. **Identity-based head detection.** Head parameters are found by comparing
   parameter object identity against ``model.head.parameters()``, never by
   string prefix, so renaming the head module cannot silently disable the rule.
3. **CPU-canonical storage with explicit materialization.** The container holds
   CPU tensors so ``state_dict`` is directly checkpointable; a method calls
   :meth:`ConsolidationState.to` once at stage start to get a device-resident
   copy. The penalty then *asserts* device agreement rather than moving tensors
   silently, which keeps it inside the project's device contract instead of
   hiding a per-step host-to-device transfer.

Two penalty shapes are supported by passing different entries:

* separate per-stage terms with a ``1/2`` factor -- Kirkpatrick's EWC form,
  ``(lambda/2) * sum_{s<t} sum_i F_i^(s) (theta_i - theta*_i^(s))^2``;
* one accumulated importance against the most recent anchor with no ``1/2`` --
  the MAS author's form, ``lambda * sum_i Omega_i (theta_i - theta*_i)^2``.
"""

from __future__ import annotations

from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import torch


class ConsolidationError(ValueError):
    """Raised when anchor / importance state violates its contract."""


def head_parameter_names(model) -> Tuple[str, ...]:
    """Names of the parameters belonging to the cumulative head module.

    Identified by parameter-object identity, never by string matching, so it
    stays correct if the head module is renamed. The cumulative head only ever
    grows along dimension 0.
    """
    head_ids = {id(p) for p in model.head.parameters()}
    return tuple(name for name, p in model.named_parameters() if id(p) in head_ids)


def _cpu_map(values: Mapping[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    return {k: v.detach().clone().cpu() for k, v in values.items()}


@dataclass(frozen=True)
class ParameterAnchor:
    """A frozen copy of every named parameter at the end of one stage."""

    stage: str
    values: Mapping[str, torch.Tensor]
    head_parameter_names: Tuple[str, ...]
    model_state_sha256: str = ""

    def __post_init__(self) -> None:
        if not isinstance(self.stage, str) or self.stage == "":
            raise ConsolidationError("anchor stage must be a non-empty string")
        for name, tensor in self.values.items():
            if tensor.requires_grad:
                raise ConsolidationError(
                    f"anchor[{name!r}] still requires grad; an anchor must be "
                    "a detached copy"
                )
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    @property
    def num_elements(self) -> int:
        return sum(int(t.numel()) for t in self.values.values())

    @property
    def num_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.values.values())

    def to(self, device) -> "ParameterAnchor":
        return ParameterAnchor(
            stage=self.stage,
            values={k: v.to(device=device) for k, v in self.values.items()},
            head_parameter_names=self.head_parameter_names,
            model_state_sha256=self.model_state_sha256,
        )


@dataclass(frozen=True)
class ParameterImportance:
    """One non-negative importance tensor per parameter."""

    stage: str
    values: Mapping[str, torch.Tensor]
    estimator: str
    num_samples: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.estimator, str) or self.estimator == "":
            raise ConsolidationError("estimator must be a non-empty string")
        for name, tensor in self.values.items():
            if tensor.requires_grad:
                raise ConsolidationError(f"importance[{name!r}] still requires grad")
            if not torch.is_floating_point(tensor):
                raise ConsolidationError(
                    f"importance[{name!r}] must be a floating tensor"
                )
            if bool((tensor < 0).any()):
                raise ConsolidationError(
                    f"importance[{name!r}] has negative entries; both supported "
                    "estimators are non-negative by construction, so a negative "
                    "value means the estimator is wrong"
                )
        object.__setattr__(self, "values", MappingProxyType(dict(self.values)))

    @property
    def num_elements(self) -> int:
        return sum(int(t.numel()) for t in self.values.values())

    @property
    def num_bytes(self) -> int:
        return sum(int(t.numel() * t.element_size()) for t in self.values.values())

    def to(self, device) -> "ParameterImportance":
        return ParameterImportance(
            stage=self.stage,
            values={k: v.to(device=device) for k, v in self.values.items()},
            estimator=self.estimator,
            num_samples=self.num_samples,
        )


@dataclass(frozen=True)
class ConsolidationEntry:
    """One stage's ``(anchor, importance)`` pair."""

    anchor: ParameterAnchor
    importance: ParameterImportance

    def __post_init__(self) -> None:
        if self.anchor.stage != self.importance.stage:
            raise ConsolidationError(
                f"anchor stage {self.anchor.stage!r} and importance stage "
                f"{self.importance.stage!r} disagree"
            )
        missing = set(self.anchor.values) - set(self.importance.values)
        if missing:
            raise ConsolidationError(
                f"importance is missing parameter(s) {sorted(missing)}"
            )
        extra = set(self.importance.values) - set(self.anchor.values)
        if extra:
            raise ConsolidationError(
                f"importance has parameter(s) absent from the anchor: {sorted(extra)}"
            )
        for name, value in self.anchor.values.items():
            if self.importance.values[name].shape != value.shape:
                raise ConsolidationError(
                    f"importance[{name!r}] shape "
                    f"{tuple(self.importance.values[name].shape)} does not match "
                    f"anchor shape {tuple(value.shape)}"
                )

    @property
    def stage(self) -> str:
        return self.anchor.stage

    def to(self, device) -> "ConsolidationEntry":
        return ConsolidationEntry(
            anchor=self.anchor.to(device), importance=self.importance.to(device)
        )


def build_anchor(model, stage: str, *, model_state_sha256: str = "") -> ParameterAnchor:
    """Snapshot every named parameter of ``model`` as a CPU anchor."""
    return ParameterAnchor(
        stage=stage,
        values=_cpu_map({n: p for n, p in model.named_parameters()}),
        head_parameter_names=head_parameter_names(model),
        model_state_sha256=model_state_sha256,
    )


def zeros_like_parameters(model) -> Dict[str, torch.Tensor]:
    """A zero accumulator shaped like every named parameter (on the model's device)."""
    return {n: torch.zeros_like(p.detach()) for n, p in model.named_parameters()}


def accumulate_importance(
    entries: Sequence[ParameterImportance], *, stage: str
) -> ParameterImportance:
    """Elementwise sum of several importance maps (the MAS accumulation rule).

    Maps from different stages can have different head widths after an
    expansion. The sum is taken over the **widest** map, with narrower maps
    zero-padded along dimension 0.

    Zero is the right filler, not a missing value: a head row that did not exist
    when an earlier stage estimated its importance genuinely received no
    importance from that stage. Truncating to the common prefix instead would
    silently discard the importance an *earlier* stage did estimate for the rows
    it introduced -- at a three-stage protocol that is exactly the head rows of
    stage 2's own new classes, left unprotected during stage 3, which is the
    opposite of what the method is for.

    Every dimension other than the first must still agree exactly.
    """
    if not entries:
        raise ConsolidationError("cannot accumulate an empty importance list")
    estimators = {e.estimator for e in entries}
    if len(estimators) != 1:
        raise ConsolidationError(
            f"cannot accumulate importance from different estimators: "
            f"{sorted(estimators)}"
        )
    names = set(entries[0].values)
    for entry in entries[1:]:
        if set(entry.values) != names:
            raise ConsolidationError(
                "cannot accumulate importance maps over different parameter sets"
            )

    total: Dict[str, torch.Tensor] = {}
    for name in names:
        tensors = [e.values[name] for e in entries]
        rows = max(t.shape[0] for t in tensors)
        rest = {tuple(t.shape[1:]) for t in tensors}
        if len(rest) != 1:
            raise ConsolidationError(
                f"importance[{name!r}] disagrees beyond dimension 0: {sorted(rest)}"
            )
        acc = torch.zeros(
            (rows, *next(iter(rest))),
            dtype=tensors[0].dtype,
            device=tensors[0].device,
        )
        for tensor in tensors:
            acc[: tensor.shape[0]] += tensor
        total[name] = acc

    return ParameterImportance(
        stage=stage,
        values=total,
        estimator=next(iter(estimators)),
        num_samples=sum(e.num_samples for e in entries),
    )


def quadratic_penalty(
    model,
    entries: Iterable[ConsolidationEntry],
    *,
    half: bool,
) -> Optional[torch.Tensor]:
    """``[1/2] * sum_entries sum_i importance_i * (theta_i - anchor_i)^2``.

    ``half=True`` gives Kirkpatrick's EWC form; ``half=False`` gives the MAS
    author's form. Returns ``None`` when there are no entries, so a first stage
    (or ``lambda = 0``) adds nothing rather than adding a zero tensor that would
    still touch the graph.

    A head parameter that has grown since the anchor was taken is compared on
    its prefix rows only. Any *other* shape disagreement is an error, not a
    silent slice.
    """
    entries = list(entries)
    if not entries:
        return None

    live = dict(model.named_parameters())
    total: Optional[torch.Tensor] = None

    for entry in entries:
        head_names = set(entry.anchor.head_parameter_names)
        for name, anchor_value in entry.anchor.values.items():
            if name not in live:
                raise ConsolidationError(
                    f"anchor parameter {name!r} is absent from the live model"
                )
            param = live[name]
            if param.device != anchor_value.device:
                raise ConsolidationError(
                    f"anchor[{name!r}] is on {anchor_value.device} but the live "
                    f"parameter is on {param.device}; call "
                    "ConsolidationState.to(device) once at stage start rather "
                    "than moving state inside the step"
                )
            importance = entry.importance.values[name]

            if param.shape == anchor_value.shape:
                delta = param - anchor_value
            elif (
                name in head_names
                and param.ndim == anchor_value.ndim
                and param.shape[0] > anchor_value.shape[0]
                and tuple(param.shape[1:]) == tuple(anchor_value.shape[1:])
            ):
                rows = anchor_value.shape[0]
                delta = param[:rows] - anchor_value
                importance = importance[:rows]
            else:
                raise ConsolidationError(
                    f"parameter {name!r} has shape {tuple(param.shape)} but its "
                    f"anchor has {tuple(anchor_value.shape)}; only a cumulative "
                    "head may grow along dimension 0"
                )

            term = (importance * delta.pow(2)).sum()
            total = term if total is None else total + term

    if total is None:
        return None
    return 0.5 * total if half else total


class ConsolidationState:
    """One ``(anchor, importance)`` pair per stage, canonically on CPU."""

    def __init__(self, entries: Iterable[ConsolidationEntry] = ()):
        self._entries: list[ConsolidationEntry] = []
        for entry in entries:
            self.add(entry)

    # -- content ----------------------------------------------------------
    def add(self, entry: ConsolidationEntry) -> "ConsolidationState":
        if not isinstance(entry, ConsolidationEntry):
            raise ConsolidationError(
                f"expected a ConsolidationEntry, got {type(entry).__name__}"
            )
        if any(e.stage == entry.stage for e in self._entries):
            raise ConsolidationError(
                f"state already holds an entry for stage {entry.stage!r}"
            )
        self._entries.append(entry)
        return self

    def __len__(self) -> int:
        return len(self._entries)

    def __iter__(self):
        return iter(self._entries)

    @property
    def entries(self) -> Tuple[ConsolidationEntry, ...]:
        return tuple(self._entries)

    @property
    def stages(self) -> Tuple[str, ...]:
        return tuple(e.stage for e in self._entries)

    def entry(self, stage: str) -> ConsolidationEntry:
        for e in self._entries:
            if e.stage == stage:
                return e
        raise KeyError(f"no consolidation entry for stage {stage!r}")

    @property
    def latest(self) -> ConsolidationEntry:
        if not self._entries:
            raise ConsolidationError("consolidation state is empty")
        return self._entries[-1]

    @property
    def num_bytes(self) -> int:
        return sum(e.anchor.num_bytes + e.importance.num_bytes for e in self._entries)

    # -- residency --------------------------------------------------------
    def to(self, device) -> "ConsolidationState":
        """A copy whose tensors live on ``device`` (call once per stage)."""
        return ConsolidationState(e.to(device) for e in self._entries)

    # -- derived forms ----------------------------------------------------
    def accumulated_entry(self, stage: str) -> ConsolidationEntry:
        """Sum every importance map and pair it with the most recent anchor.

        This is the MAS form: one accumulated Omega against the anchor taken at
        the most recent stage boundary.
        """
        if not self._entries:
            raise ConsolidationError("consolidation state is empty")
        total = accumulate_importance(
            [e.importance for e in self._entries], stage=stage
        )
        latest = self._entries[-1].anchor
        anchor = ParameterAnchor(
            stage=stage,
            values={
                name: value[: total.values[name].shape[0]]
                if value.shape[0] != total.values[name].shape[0]
                else value
                for name, value in latest.values.items()
            },
            head_parameter_names=latest.head_parameter_names,
            model_state_sha256=latest.model_state_sha256,
        )
        return ConsolidationEntry(anchor=anchor, importance=total)

    # -- serialization ----------------------------------------------------
    def state_dict(self) -> dict:
        return {
            "entries": [
                {
                    "stage": e.stage,
                    "anchor": _cpu_map(e.anchor.values),
                    "anchor_head_parameter_names": list(e.anchor.head_parameter_names),
                    "anchor_model_state_sha256": e.anchor.model_state_sha256,
                    "importance": _cpu_map(e.importance.values),
                    "estimator": e.importance.estimator,
                    "num_samples": e.importance.num_samples,
                }
                for e in self._entries
            ]
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self._entries = []
        for raw in state["entries"]:
            self.add(
                ConsolidationEntry(
                    anchor=ParameterAnchor(
                        stage=raw["stage"],
                        values=raw["anchor"],
                        head_parameter_names=tuple(raw["anchor_head_parameter_names"]),
                        model_state_sha256=raw["anchor_model_state_sha256"],
                    ),
                    importance=ParameterImportance(
                        stage=raw["stage"],
                        values=raw["importance"],
                        estimator=raw["estimator"],
                        num_samples=raw["num_samples"],
                    ),
                )
            )

    def describe(self) -> dict:
        return {
            "stages": list(self.stages),
            "estimator": (
                self._entries[0].importance.estimator if self._entries else None
            ),
            "num_entries": len(self._entries),
            "num_bytes": self.num_bytes,
            "importance_samples": {
                e.stage: e.importance.num_samples for e in self._entries
            },
        }
