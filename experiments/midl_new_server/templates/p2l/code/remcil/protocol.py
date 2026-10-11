"""MD-MCIL protocol specification.

A strict, model-decoupled, config-driven description of a *mixed-dimensional*
class-incremental protocol:

* the global (append-only) class order,
* the ordered stages and the classes each stage introduces,
* the declared input **sources** (e.g. a native-2D source and a native-3D
  source) and, **per stage and per source**, which classes that source may
  supervise,
* the common source-sampling / source-weighting policy,
* the data binding (preprocessing version, label version, manifest hashes).

This module defines *semantics only*. It does not know about datasets, models,
tokenizers, losses, or trainers, and it never becomes an input to
``model.forward()``.

Design invariants
-----------------

1. **Append-only class order.** ``global_classes`` must equal the concatenation
   of ``introduced_classes`` across stages in stage order. Therefore the set of
   classes seen at any stage is always a *prefix* of the global order and a
   class's global row index never changes. This is what makes a single
   cumulative head legal.
2. **Source-specific supervision.** Supervision scope is a function of
   ``(stage, source)``, never of the stage alone. A class that is seen but not
   supervised by a given source at a given stage must be masked, even if the raw
   annotation for it exists.
3. **Nothing is hardcoded.** Stage count, class count, group sizes, cumulative
   head sizes and the number of sources are all read from configuration. No
   module in this package may hardcode a stage name, a class name, a class
   count, or the number of head expansions.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence, Tuple, Union

SUPPORTED_SCHEMA_VERSION = 2

SUPERVISION_POLICIES = frozenset({"introduced_only", "seen", "source_first_open"})
COMPANION_POLICIES = frozenset({"deterministic_cycle"})
LEGAL_TENSOR_RANKS = frozenset({4, 5})

_TOP_LEVEL_KEYS = frozenset(
    {
        "schema_version",
        "protocol_id",
        "protocol_version",
        "supervision_policy",
        "sources",
        "global_classes",
        "stages",
        "source_sampling",
        "data_binding",
    }
)
_SOURCE_KEYS = frozenset({"name", "tensor_rank", "dataset"})
_STAGE_KEYS = frozenset({"name", "introduced_classes", "supervised_classes_by_source"})
_SAMPLING_KEYS = frozenset({"anchor_source", "companion_policy", "loss_weights", "exposure_by_stage"})
_DATA_BINDING_KEYS = frozenset(
    {"preprocessing_version", "label_version", "manifest_sha256"}
)

_WEIGHT_SUM_TOLERANCE = 1e-9


class ProtocolSpecError(ValueError):
    """Raised when a protocol specification is malformed or unsupported."""


# ---------------------------------------------------------------------------
# Canonical serialization helpers (shared with the checkpoint contract)
# ---------------------------------------------------------------------------
def canonical_json_bytes(payload: Any) -> bytes:
    """Deterministic JSON bytes for a JSON-compatible payload."""
    return json.dumps(
        payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False
    ).encode("utf-8")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_hex64(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(c in "0123456789abcdef" for c in value)
    )


def _require_non_empty_str(value: Any, what: str) -> str:
    if not isinstance(value, str) or value == "":
        raise ProtocolSpecError(f"{what} must be a non-empty string, got {value!r}")
    return value


def _require_str_list(value: Any, what: str) -> Tuple[str, ...]:
    if not isinstance(value, list):
        raise ProtocolSpecError(f"{what} must be a list, got {type(value).__name__}")
    if not all(isinstance(v, str) and v != "" for v in value):
        raise ProtocolSpecError(f"{what} entries must be non-empty strings")
    if len(set(value)) != len(value):
        raise ProtocolSpecError(f"{what} has duplicate entries")
    return tuple(value)


def _reject_unknown(data: Mapping[str, Any], allowed: frozenset, what: str) -> None:
    extra = set(data.keys()) - allowed
    if extra:
        raise ProtocolSpecError(f"unknown {what} field(s): {sorted(extra)}")


# ---------------------------------------------------------------------------
# Component specs
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceSpec:
    """One declared input source.

    ``tensor_rank`` is the rank of a *collated batch* from this source:
    ``4`` for a native-2D image batch ``[B, C, H, W]`` and ``5`` for a native-3D
    volume batch ``[B, C, D, H, W]``. It exists so that batch construction and
    evaluation can be validated and grouped; the model itself routes on
    ``x.ndim`` and never receives a source name.

    ``dataset`` is a provenance identifier only. It must never reach
    ``model.forward()``.
    """

    name: str
    tensor_rank: int
    dataset: str

    def __post_init__(self) -> None:
        _require_non_empty_str(self.name, "source 'name'")
        _require_non_empty_str(self.dataset, "source 'dataset'")
        if isinstance(self.tensor_rank, bool) or not isinstance(self.tensor_rank, int):
            raise ProtocolSpecError("source 'tensor_rank' must be an int")
        if self.tensor_rank not in LEGAL_TENSOR_RANKS:
            raise ProtocolSpecError(
                f"source {self.name!r} 'tensor_rank' must be one of "
                f"{sorted(LEGAL_TENSOR_RANKS)}, got {self.tensor_rank}"
            )

    @property
    def native_dim(self) -> int:
        """Spatial dimensionality implied by ``tensor_rank`` (4 -> 2, 5 -> 3)."""
        return self.tensor_rank - 2

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "tensor_rank": self.tensor_rank,
            "dataset": self.dataset,
        }


@dataclass(frozen=True)
class StageSpec:
    """A single continual stage.

    ``name`` is protocol metadata (e.g. ``"T0"``). It may be consumed by
    trainers, configs, checkpoints and reports, but must never become an input
    to ``model.forward()``.

    ``supervised_by_source`` is stored as a sorted tuple of
    ``(source_name, classes)`` pairs so the whole spec stays hashable and
    canonically serializable. Use :meth:`supervised_classes_by_source` for
    mapping-style access.
    """

    name: str
    introduced_classes: Tuple[str, ...]
    supervised_by_source: Tuple[Tuple[str, Tuple[str, ...]], ...]

    @property
    def supervised_classes_by_source(self) -> Mapping[str, Tuple[str, ...]]:
        return MappingProxyType(dict(self.supervised_by_source))

    @property
    def source_names(self) -> Tuple[str, ...]:
        return tuple(name for name, _ in self.supervised_by_source)

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "introduced_classes": list(self.introduced_classes),
            "supervised_classes_by_source": {
                source: list(classes) for source, classes in self.supervised_by_source
            },
        }


@dataclass(frozen=True)
class SourceSamplingPolicy:
    """The benchmark-wide source sampling and loss-weighting policy.

    Every method must use this identical policy, so that the only free variable
    across baselines is the continual-learning mechanism.

    * ``anchor_source`` -- one training epoch is defined as exactly one full pass
      over this source's current-stage data.
    * ``companion_policy`` -- how the other sources are aligned to the anchor.
      ``"deterministic_cycle"``: each anchor micro-batch is paired with one
      micro-batch drawn by a deterministic cycling pass over the companion
      source, so the companion source's coverage does not depend on the global
      RNG.
    * ``loss_weights`` -- the fixed per-source weights used to combine the
      per-source current-task losses. Must be positive and sum to 1.
    """

    anchor_source: str
    companion_policy: str
    weights: Tuple[Tuple[str, float], ...]
    exposure_by_stage: Tuple[Tuple[str, Tuple[Tuple[str, float], ...]], ...] = ()

    @property
    def loss_weights(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self.weights))

    def weight(self, source: str) -> float:
        for name, value in self.weights:
            if name == source:
                return value
        raise KeyError(f"no loss weight declared for source {source!r}")

    def to_dict(self) -> dict:
        return {
            "anchor_source": self.anchor_source,
            "companion_policy": self.companion_policy,
            "loss_weights": {name: value for name, value in self.weights},
            **({"exposure_by_stage": {t: dict(w) for t,w in self.exposure_by_stage}} if self.exposure_by_stage else {}),
        }


@dataclass(frozen=True)
class DataBinding:
    """Binding of the protocol to a concrete, versioned data realization.

    ``manifest_sha256`` maps a logical manifest name (e.g.
    ``"mimic_t0_train"``) to the sha256 of the frozen manifest file. An empty
    string means "declared but not yet frozen" -- legal during synthetic
    development, and intended to be rejected by the formal-run preflight.
    """

    preprocessing_version: str
    label_version: str
    manifests: Tuple[Tuple[str, str], ...]

    @property
    def manifest_sha256(self) -> Mapping[str, str]:
        return MappingProxyType(dict(self.manifests))

    @property
    def all_manifests_frozen(self) -> bool:
        return len(self.manifests) > 0 and all(
            _is_hex64(value) for _, value in self.manifests
        )

    def to_dict(self) -> dict:
        return {
            "preprocessing_version": self.preprocessing_version,
            "label_version": self.label_version,
            "manifest_sha256": {name: value for name, value in self.manifests},
        }


# ---------------------------------------------------------------------------
# ProtocolSpec
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class ProtocolSpec:
    """A validated mixed-dimensional class-incremental protocol specification."""

    schema_version: int
    protocol_id: str
    protocol_version: str
    supervision_policy: str
    sources: Tuple[SourceSpec, ...]
    global_classes: Tuple[str, ...]
    stages: Tuple[StageSpec, ...]
    source_sampling: SourceSamplingPolicy
    data_binding: DataBinding

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_class_to_index",
            {name: i for i, name in enumerate(self.global_classes)},
        )
        object.__setattr__(
            self, "_stage_by_name", {stage.name: stage for stage in self.stages}
        )
        object.__setattr__(
            self,
            "_stage_index_by_name",
            {stage.name: i for i, stage in enumerate(self.stages)},
        )
        object.__setattr__(
            self, "_source_by_name", {source.name: source for source in self.sources}
        )

    # ------------------------------------------------------------------
    # Construction / loading
    # ------------------------------------------------------------------
    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ProtocolSpec":
        return _build_and_validate(cls, data)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "ProtocolSpec":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    # ------------------------------------------------------------------
    # Global class space
    # ------------------------------------------------------------------
    @property
    def num_classes(self) -> int:
        return len(self.global_classes)

    @property
    def class_to_index(self) -> Mapping[str, int]:
        """Read-only mapping from global class name to its global index."""
        return MappingProxyType(self._class_to_index)

    @property
    def global_label_map(self) -> Mapping[str, int]:
        """Alias of :attr:`class_to_index` (the protocol's global label map)."""
        return self.class_to_index

    def class_index(self, class_name: str) -> int:
        if class_name not in self._class_to_index:
            raise KeyError(f"unknown class {class_name!r}")
        return self._class_to_index[class_name]

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------
    @property
    def source_names(self) -> Tuple[str, ...]:
        return tuple(source.name for source in self.sources)

    def get_source(self, source: Union[str, SourceSpec]) -> SourceSpec:
        name = source.name if isinstance(source, SourceSpec) else source
        if not isinstance(name, str):
            raise TypeError(f"cannot resolve source from {source!r}")
        if name not in self._source_by_name:
            raise KeyError(f"unknown source {name!r}")
        return self._source_by_name[name]

    def sources_with_rank(self, tensor_rank: int) -> Tuple[SourceSpec, ...]:
        return tuple(s for s in self.sources if s.tensor_rank == tensor_rank)

    # ------------------------------------------------------------------
    # Stage resolution
    # ------------------------------------------------------------------
    @property
    def stage_names(self) -> Tuple[str, ...]:
        return tuple(stage.name for stage in self.stages)

    @property
    def num_stages(self) -> int:
        return len(self.stages)

    def _resolve_stage(self, stage: Union[str, int, StageSpec]) -> StageSpec:
        if isinstance(stage, StageSpec):
            name = stage.name
        elif isinstance(stage, str):
            name = stage
        elif isinstance(stage, int) and not isinstance(stage, bool):
            if stage < 0 or stage >= len(self.stages):
                raise IndexError(f"stage index {stage} out of range")
            return self.stages[stage]
        else:
            raise TypeError(f"cannot resolve stage from {stage!r}")
        if name not in self._stage_by_name:
            raise KeyError(f"unknown stage {name!r}")
        return self._stage_by_name[name]

    def get_stage(self, stage: Union[str, int, StageSpec]) -> StageSpec:
        return self._resolve_stage(stage)

    def stage_index(self, stage: Union[str, int, StageSpec]) -> int:
        return self._stage_index_by_name[self._resolve_stage(stage).name]

    def next_stage(self, stage: Union[str, int, StageSpec]) -> Optional[str]:
        """Name of the stage immediately after ``stage``, or ``None`` if last."""
        idx = self.stage_index(stage)
        if idx + 1 >= len(self.stages):
            return None
        return self.stages[idx + 1].name

    def previous_stage_names(
        self, stage: Union[str, int, StageSpec]
    ) -> Tuple[str, ...]:
        """Names of every stage strictly before ``stage``, in stage order."""
        idx = self.stage_index(stage)
        return tuple(s.name for s in self.stages[:idx])

    def is_first_stage(self, stage: Union[str, int, StageSpec]) -> bool:
        return self.stage_index(stage) == 0

    # ------------------------------------------------------------------
    # Class-set semantics
    # ------------------------------------------------------------------
    def introduced_classes(self, stage: Union[str, int, StageSpec]) -> Tuple[str, ...]:
        return self._resolve_stage(stage).introduced_classes

    def seen_classes(self, stage: Union[str, int, StageSpec]) -> Tuple[str, ...]:
        """Union of ``introduced_classes`` up to and including ``stage``.

        Returned in global index order. By the append-only invariant this is
        always the global prefix ``global_classes[:cumulative_head_size(stage)]``.
        """
        idx = self.stage_index(stage)
        seen: Tuple[str, ...] = ()
        for s in self.stages[: idx + 1]:
            seen += s.introduced_classes
        return tuple(sorted(seen, key=self._class_to_index.__getitem__))

    def supervised_classes(
        self, stage: Union[str, int, StageSpec], source: Union[str, SourceSpec]
    ) -> Tuple[str, ...]:
        """Classes that ``source`` may supervise at ``stage``.

        Supervision scope is always a function of ``(stage, source)``. There is
        deliberately no stage-only variant: using a union over sources as a mask
        would let a source supervise a class it has no annotation authority for.
        """
        spec = self._resolve_stage(stage)
        name = self.get_source(source).name
        mapping = dict(spec.supervised_by_source)
        if name not in mapping:
            raise KeyError(
                f"stage {spec.name!r} declares no supervision for source {name!r}"
            )
        return mapping[name]

    def introduced_class_indices(
        self, stage: Union[str, int, StageSpec]
    ) -> Tuple[int, ...]:
        return self._indices(self.introduced_classes(stage))

    def seen_class_indices(self, stage: Union[str, int, StageSpec]) -> Tuple[int, ...]:
        return self._indices(self.seen_classes(stage))

    def supervised_class_indices(
        self, stage: Union[str, int, StageSpec], source: Union[str, SourceSpec]
    ) -> Tuple[int, ...]:
        return self._indices(self.supervised_classes(stage, source))

    def cumulative_head_size(self, stage: Union[str, int, StageSpec]) -> int:
        """Cumulative head size at ``stage`` (number of seen classes)."""
        return len(self.seen_classes(stage))

    # Backwards-compatible alias used by the checkpoint / stage-transition code.
    def head_num_classes(self, stage: Union[str, int, StageSpec]) -> int:
        return self.cumulative_head_size(stage)

    def stage_supervision_mask(
        self, stage: Union[str, int, StageSpec], source: Union[str, SourceSpec]
    ) -> Tuple[bool, ...]:
        """Length-``num_classes`` bool mask of classes ``source`` may supervise.

        This is the *source-stage-level* supervision scope. It is not the final
        per-sample valid mask: a sample additionally needs an actual observation
        for a position to become valid.
        """
        supervised = set(self.supervised_class_indices(stage, source))
        return tuple(i in supervised for i in range(self.num_classes))

    # ------------------------------------------------------------------
    # Evaluation scope
    # ------------------------------------------------------------------
    def evaluation_class_indices(
        self, stage: Union[str, int, StageSpec], source: Union[str, SourceSpec]
    ) -> Tuple[int, ...]:
        """Classes ``source`` is evaluated on at ``stage``.

        This is **not** the training supervision scope. A held-out test set
        carries every label its dataset annotates, so at stage ``t`` a source is
        evaluated on every class it supervises at *any* stage, intersected with
        the classes already seen at ``t``:

            evaluation_scope(t, s) = source_class_indices(s) INTERSECT seen(t)

        Training scope is per-stage and forbids old labels; evaluation scope is
        cumulative and requires them. Conflating the two would either hide
        forgetting (evaluating only new classes) or fabricate supervision
        (training on old ones).
        """
        seen = set(self.seen_class_indices(stage))
        return tuple(i for i in self.source_class_indices(source) if i in seen)

    def evaluation_mask(
        self, stage: Union[str, int, StageSpec], source: Union[str, SourceSpec]
    ) -> Tuple[bool, ...]:
        """Length-``num_classes`` bool mask of :meth:`evaluation_class_indices`."""
        scope = set(self.evaluation_class_indices(stage, source))
        return tuple(i in scope for i in range(self.num_classes))

    # ------------------------------------------------------------------
    # Cross-source class roles (evaluation aggregation helpers)
    # ------------------------------------------------------------------
    def source_class_indices(self, source: Union[str, SourceSpec]) -> Tuple[int, ...]:
        """Every class this source supervises at some stage, in global order."""
        name = self.get_source(source).name
        found = set()
        for stage in self.stages:
            mapping = dict(stage.supervised_by_source)
            for class_name in mapping.get(name, ()):
                found.add(self._class_to_index[class_name])
        return tuple(sorted(found))

    def sources_supervising(self, class_name: str) -> Tuple[str, ...]:
        """Names of every source that supervises ``class_name`` at some stage."""
        self.class_index(class_name)  # validate
        names = []
        for source in self.sources:
            for stage in self.stages:
                mapping = dict(stage.supervised_by_source)
                if class_name in mapping.get(source.name, ()):
                    names.append(source.name)
                    break
        return tuple(names)

    @property
    def shared_class_indices(self) -> Tuple[int, ...]:
        """Classes supervised by more than one source (cross-dimensional labels)."""
        return tuple(
            i
            for i, name in enumerate(self.global_classes)
            if len(self.sources_supervising(name)) > 1
        )

    def exclusive_class_indices(
        self, source: Union[str, SourceSpec]
    ) -> Tuple[int, ...]:
        """Classes supervised only by ``source``."""
        name = self.get_source(source).name
        return tuple(
            i
            for i, class_name in enumerate(self.global_classes)
            if self.sources_supervising(class_name) == (name,)
        )

    # ------------------------------------------------------------------
    # Snapshot / hash
    # ------------------------------------------------------------------
    def to_dict(self) -> dict:
        """Canonical JSON-compatible snapshot (round-trips through from_dict)."""
        return {
            "schema_version": self.schema_version,
            "protocol_id": self.protocol_id,
            "protocol_version": self.protocol_version,
            "supervision_policy": self.supervision_policy,
            "sources": [s.to_dict() for s in self.sources],
            "global_classes": list(self.global_classes),
            "stages": [s.to_dict() for s in self.stages],
            "source_sampling": self.source_sampling.to_dict(),
            "data_binding": self.data_binding.to_dict(),
        }

    @property
    def protocol_sha256(self) -> str:
        """Stable hash over the full canonical snapshot.

        Every field that can change training semantics -- including the
        per-source supervision masks, the source-sampling policy and the data
        binding -- is inside the hash, so a checkpoint can never be silently
        reinterpreted under a different protocol.
        """
        return sha256_hex(canonical_json_bytes(self.to_dict()))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _indices(self, classes: Sequence[str]) -> Tuple[int, ...]:
        return tuple(self._class_to_index[name] for name in classes)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def _validate_sources(raw: Any) -> Tuple[SourceSpec, ...]:
    if not isinstance(raw, list) or len(raw) == 0:
        raise ProtocolSpecError("'sources' must be a non-empty list")
    sources = []
    for entry in raw:
        if not isinstance(entry, Mapping):
            raise ProtocolSpecError("each source must be a JSON object")
        _reject_unknown(entry, _SOURCE_KEYS, "source")
        for field in ("name", "tensor_rank", "dataset"):
            if field not in entry:
                raise ProtocolSpecError(f"source missing {field!r}")
        sources.append(
            SourceSpec(
                name=entry["name"],
                tensor_rank=entry["tensor_rank"],
                dataset=entry["dataset"],
            )
        )
    names = [s.name for s in sources]
    if len(set(names)) != len(names):
        raise ProtocolSpecError("duplicate source name")
    return tuple(sources)


def _validate_sampling(raw: Any, source_names: Tuple[str, ...]) -> SourceSamplingPolicy:
    if not isinstance(raw, Mapping):
        raise ProtocolSpecError("'source_sampling' must be a JSON object")
    _reject_unknown(raw, _SAMPLING_KEYS, "source_sampling")
    for field in sorted(_SAMPLING_KEYS - {"exposure_by_stage"}):
        if field not in raw:
            raise ProtocolSpecError(f"'source_sampling' missing {field!r}")

    anchor = _require_non_empty_str(raw["anchor_source"], "'anchor_source'")
    if anchor not in source_names:
        raise ProtocolSpecError(
            f"'anchor_source' {anchor!r} is not a declared source {list(source_names)}"
        )

    companion = _require_non_empty_str(raw["companion_policy"], "'companion_policy'")
    if companion not in COMPANION_POLICIES:
        raise ProtocolSpecError(
            f"unsupported 'companion_policy' {companion!r}; "
            f"supported: {sorted(COMPANION_POLICIES)}"
        )

    weights_raw = raw["loss_weights"]
    if not isinstance(weights_raw, Mapping):
        raise ProtocolSpecError("'loss_weights' must be a JSON object")
    if set(weights_raw.keys()) != set(source_names):
        raise ProtocolSpecError(
            "'loss_weights' keys must be exactly the declared sources "
            f"{sorted(source_names)}, got {sorted(weights_raw.keys())}"
        )
    weights = []
    for name in source_names:
        value = weights_raw[name]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ProtocolSpecError(f"loss weight for {name!r} must be a number")
        value = float(value)
        if value <= 0.0:
            raise ProtocolSpecError(
                f"loss weight for {name!r} must be > 0, got {value!r}"
            )
        weights.append((name, value))
    total = sum(v for _, v in weights)
    if abs(total - 1.0) > _WEIGHT_SUM_TOLERANCE:
        raise ProtocolSpecError(f"'loss_weights' must sum to 1.0, got {total!r}")

    exposure = []
    for stage, fractions in raw.get("exposure_by_stage", {}).items():
        if set(fractions) != set(source_names) or any(not 0 < float(x) < 1 for x in fractions.values()):
            raise ProtocolSpecError("exposure fractions must cover all sources and be positive")
        if abs(sum(fractions.values()) - 1) > 1e-9:
            raise ProtocolSpecError("exposure fractions must sum to one")
        exposure.append((stage, tuple(sorted((k,float(v)) for k,v in fractions.items()))))
    return SourceSamplingPolicy(
        anchor_source=anchor, companion_policy=companion, weights=tuple(weights), exposure_by_stage=tuple(sorted(exposure))
    )


def _validate_data_binding(raw: Any) -> DataBinding:
    if not isinstance(raw, Mapping):
        raise ProtocolSpecError("'data_binding' must be a JSON object")
    _reject_unknown(raw, _DATA_BINDING_KEYS, "data_binding")
    for field in sorted(_DATA_BINDING_KEYS):
        if field not in raw:
            raise ProtocolSpecError(f"'data_binding' missing {field!r}")
    preprocessing = _require_non_empty_str(
        raw["preprocessing_version"], "'preprocessing_version'"
    )
    label_version = _require_non_empty_str(raw["label_version"], "'label_version'")
    manifests_raw = raw["manifest_sha256"]
    if not isinstance(manifests_raw, Mapping):
        raise ProtocolSpecError("'manifest_sha256' must be a JSON object")
    manifests = []
    for name in sorted(manifests_raw.keys()):
        if not isinstance(name, str) or name == "":
            raise ProtocolSpecError("'manifest_sha256' keys must be non-empty strings")
        value = manifests_raw[name]
        if value != "" and not _is_hex64(value):
            raise ProtocolSpecError(
                f"'manifest_sha256[{name}]' must be '' (not yet frozen) or 64 "
                f"lowercase hex chars, got {value!r}"
            )
        manifests.append((name, value))
    return DataBinding(
        preprocessing_version=preprocessing,
        label_version=label_version,
        manifests=tuple(manifests),
    )


def _validate_stages(
    raw: Any,
    global_classes: Tuple[str, ...],
    source_names: Tuple[str, ...],
    supervision_policy: str,
) -> Tuple[StageSpec, ...]:
    if not isinstance(raw, list) or len(raw) == 0:
        raise ProtocolSpecError("'stages' must be a non-empty list")

    global_set = set(global_classes)
    stage_names = []
    introduced_seen: set = set()
    opened_cells = set()
    concatenated = []
    stages = []

    for entry in raw:
        if not isinstance(entry, Mapping):
            raise ProtocolSpecError("each stage must be a JSON object")
        _reject_unknown(entry, _STAGE_KEYS, "stage")
        for field in sorted(_STAGE_KEYS):
            if field not in entry:
                raise ProtocolSpecError(f"stage missing {field!r}")

        name = _require_non_empty_str(entry["name"], "stage 'name'")
        stage_names.append(name)

        introduced = _require_str_list(
            entry["introduced_classes"], f"stage {name!r} 'introduced_classes'"
        )
        if len(introduced) == 0:
            raise ProtocolSpecError(f"stage {name!r} must introduce at least one class")
        for c in introduced:
            if c not in global_set:
                raise ProtocolSpecError(
                    f"stage {name!r} introduces {c!r}, which is not in 'global_classes'"
                )
            if c in introduced_seen:
                raise ProtocolSpecError(f"class {c!r} introduced in multiple stages")
            introduced_seen.add(c)
            concatenated.append(c)

        seen_so_far = set(concatenated)

        by_source_raw = entry["supervised_classes_by_source"]
        if not isinstance(by_source_raw, Mapping):
            raise ProtocolSpecError(
                f"stage {name!r} 'supervised_classes_by_source' must be a JSON object"
            )
        if set(by_source_raw.keys()) != set(source_names):
            raise ProtocolSpecError(
                f"stage {name!r} 'supervised_classes_by_source' keys must be exactly "
                f"the declared sources {sorted(source_names)}, got "
                f"{sorted(by_source_raw.keys())}"
            )
        by_source = []
        for source_name in sorted(source_names):
            classes = _require_str_list(
                by_source_raw[source_name],
                f"stage {name!r} supervised classes for source {source_name!r}",
            )
            if len(classes) == 0:
                raise ProtocolSpecError(
                    f"stage {name!r} source {source_name!r} supervises no class; "
                    "every source must have at least one supervised class at "
                    "every stage"
                )
            for c in classes:
                if c not in global_set:
                    raise ProtocolSpecError(
                        f"stage {name!r} source {source_name!r} supervises {c!r}, "
                        "which is not in 'global_classes'"
                    )
                if c not in seen_so_far:
                    raise ProtocolSpecError(
                        f"stage {name!r} source {source_name!r} supervises {c!r} "
                        "before it is introduced (unseen class)"
                    )
                if supervision_policy == "introduced_only" and c not in introduced:
                    raise ProtocolSpecError(
                        f"stage {name!r} source {source_name!r} supervises {c!r}, "
                        "which is not introduced at this stage; supervision_policy "
                        "'introduced_only' forbids supervising previously seen "
                        "classes"
                    )
            if supervision_policy == "source_first_open":
                for c in classes:
                    if (c,source_name) in opened_cells:
                        raise ProtocolSpecError("source_first_open cannot reopen a supervised cell")
                    opened_cells.add((c,source_name))
            by_source.append((source_name, classes))

        stages.append(
            StageSpec(
                name=name,
                introduced_classes=introduced,
                supervised_by_source=tuple(by_source),
            )
        )

    if len(set(stage_names)) != len(stage_names):
        raise ProtocolSpecError("duplicate stage name")

    missing = sorted(global_set - introduced_seen)
    if missing:
        raise ProtocolSpecError(f"class(es) never introduced by any stage: {missing}")
    if tuple(concatenated) != global_classes:
        raise ProtocolSpecError(
            "'global_classes' must equal the concatenation of "
            "'introduced_classes' in stage order (append-only class order)"
        )

    return tuple(stages)


def _build_and_validate(cls, data: Mapping[str, Any]) -> "ProtocolSpec":
    if not isinstance(data, Mapping):
        raise ProtocolSpecError("protocol spec must be a JSON object")
    _reject_unknown(data, _TOP_LEVEL_KEYS, "top-level")
    for field in sorted(_TOP_LEVEL_KEYS):
        if field not in data:
            raise ProtocolSpecError(f"missing {field!r}")

    schema_version = data["schema_version"]
    if isinstance(schema_version, bool) or not isinstance(schema_version, int):
        raise ProtocolSpecError("'schema_version' must be an integer")
    if schema_version != SUPPORTED_SCHEMA_VERSION:
        raise ProtocolSpecError(
            f"unsupported schema_version {schema_version!r}; "
            f"supported: {SUPPORTED_SCHEMA_VERSION}"
        )

    protocol_id = _require_non_empty_str(data["protocol_id"], "'protocol_id'")
    protocol_version = _require_non_empty_str(
        data["protocol_version"], "'protocol_version'"
    )

    supervision_policy = _require_non_empty_str(
        data["supervision_policy"], "'supervision_policy'"
    )
    if supervision_policy not in SUPERVISION_POLICIES:
        raise ProtocolSpecError(
            f"unsupported 'supervision_policy' {supervision_policy!r}; "
            f"supported: {sorted(SUPERVISION_POLICIES)}"
        )

    sources = _validate_sources(data["sources"])
    source_names = tuple(s.name for s in sources)

    global_classes = _require_str_list(data["global_classes"], "'global_classes'")
    if len(global_classes) == 0:
        raise ProtocolSpecError("'global_classes' must not be empty")

    stages = _validate_stages(
        data["stages"], global_classes, source_names, supervision_policy
    )
    sampling = _validate_sampling(data["source_sampling"], source_names)
    if sampling.exposure_by_stage and {t for t,_ in sampling.exposure_by_stage} != {s.name for s in stages}:
        raise ProtocolSpecError("exposure schedule must specify every stage exactly once")
    data_binding = _validate_data_binding(data["data_binding"])

    return cls(
        schema_version=schema_version,
        protocol_id=protocol_id,
        protocol_version=protocol_version,
        supervision_policy=supervision_policy,
        sources=sources,
        global_classes=global_classes,
        stages=stages,
        source_sampling=sampling,
        data_binding=data_binding,
    )


# ---------------------------------------------------------------------------
# Convenience
# ---------------------------------------------------------------------------
def load_protocol_spec(path: Union[str, Path]) -> ProtocolSpec:
    """Load and validate a protocol spec from a JSON file."""
    return ProtocolSpec.from_json(path)


def protocol_snapshot(spec: ProtocolSpec) -> dict:
    """Canonical JSON-compatible snapshot of a protocol spec."""
    return spec.to_dict()


def protocol_sha256(spec: ProtocolSpec) -> str:
    """Stable hash of a protocol spec's canonical snapshot."""
    return spec.protocol_sha256
