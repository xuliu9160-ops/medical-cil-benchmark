"""Checkpoint contract (``checkpoint_format_version = 4``).

Two kinds of checkpoint share one file format:

``kind = "canonical"``
    The stage-boundary model snapshot every baseline starts a stage from. It
    stores the model, its exact architecture, the full protocol snapshot and the
    stage position -- and nothing about a particular run's optimizer, schedule
    or RNG. Its ``model_state_sha256`` is the fairness anchor: every method's
    stage-``t`` run must record the same one.

``kind = "resume"``
    Everything a canonical checkpoint has, **plus** the runtime state needed to
    continue at a saved epoch boundary: optimizer state, scheduler state,
    global RNG state, epoch / global-step counters, and the method's own state.

Payload
-------

===============================  =============================================
``checkpoint_format_version``    ``4``
``kind``                         ``"canonical"`` | ``"resume"``
``protocol_snapshot``            dict -- the full ProtocolSpec snapshot
``protocol_sha256``              str  -- hash of that snapshot
``protocol_id`` / ``protocol_version``  str
``data_manifest_sha256``         dict -- realized manifest hashes
``architecture_snapshot``        dict -- the full ModelConfig
``architecture_sha256``          str
``architecture_name``            str
``model_state_dict``             dict[str, Tensor] -- detached CPU clones
``model_state_sha256``           str
``model_init_seed`` / ``head_init_seed``  int
``current_stage``                str
``current_stage_index``          int
``current_head_num_classes``     int
``seen_class_indices``           list[int]
``epoch`` / ``global_step``      int | None
``optimizer_state_dict``         dict | None
``scheduler_state``              dict | None
``rng_state``                    dict | None
``method_name``                  str
``method_state``                 dict | None -- embedded state, or None
``method_state_sha256``          str | None
``method_state_ref``             dict | None -- {path, sha256, version} when the
                                 state lives in a sibling file instead
``protocol_path``                str | None -- provenance only, not truth
===============================  =============================================

The protocol *snapshot* (not just its path) is the source of truth, so editing
the JSON on disk later can never reinterpret an existing checkpoint. The
snapshot includes the per-source supervision masks, the sampling policy and the
data binding, so a checkpoint cannot be reused under a different 2D/3D
supervision split either.

Stage transitions
-----------------

`assert_legal_stage_transition` enforces that a stage-``t`` checkpoint may only
be advanced to stage ``t + 1``. Skipping a stage, revisiting an earlier one, or
"continuing" from an unrelated stage are all rejected, because the cumulative
head width and the class prefix would no longer correspond.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import torch

from remcil.models.config import (
    ModelConfig,
    model_config_from_dict,
    model_config_to_dict,
)
from remcil.models.model import REMCILModel
from remcil.protocol import (
    ProtocolSpec,
    ProtocolSpecError,
    canonical_json_bytes,
    protocol_sha256,
    protocol_snapshot,
    sha256_hex,
)
from remcil.training.rng import capture_rng_state, restore_rng_state

CHECKPOINT_FORMAT_VERSION = 4
DEFAULT_ARCHITECTURE_NAME = "remcil-core"

CANONICAL_KIND = "canonical"
RESUME_KIND = "resume"
LEGAL_KINDS = frozenset({CANONICAL_KIND, RESUME_KIND})

_REQUIRED_KEYS = frozenset(
    {
        "checkpoint_format_version",
        "kind",
        "protocol_snapshot",
        "protocol_sha256",
        "protocol_id",
        "protocol_version",
        "data_manifest_sha256",
        "architecture_snapshot",
        "architecture_sha256",
        "architecture_name",
        "model_state_dict",
        "model_state_sha256",
        "model_init_seed",
        "head_init_seed",
        "current_stage",
        "current_stage_index",
        "current_head_num_classes",
        "seen_class_indices",
        "epoch",
        "global_step",
        "optimizer_state_dict",
        "scheduler_state",
        "rng_state",
        "method_name",
        "method_state",
        "method_state_sha256",
        "method_state_ref",
    }
)


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------
class CheckpointError(Exception):
    """Base class for checkpoint failures."""


class CheckpointFormatError(CheckpointError):
    """Unsupported or malformed checkpoint format."""


class CheckpointIntegrityError(CheckpointError):
    """A stored hash does not match the recomputed hash (corruption detected)."""


class CheckpointProtocolMismatch(CheckpointError):
    """The stored protocol snapshot does not match the expected protocol spec."""


class CheckpointConsistencyError(CheckpointError):
    """Checkpoint metadata is internally inconsistent."""


class IllegalStageTransition(CheckpointError):
    """An attempt to advance a checkpoint to something other than the next stage."""


# ---------------------------------------------------------------------------
# Fingerprints
# ---------------------------------------------------------------------------
def _tensor_bytes(t: torch.Tensor) -> bytes:
    """Raw byte representation of a tensor's values (device/dtype-agnostic)."""
    flat = t.detach().cpu().contiguous().flatten()
    return flat.view(torch.uint8).numpy().tobytes()


def model_state_sha256(state_dict) -> str:
    """Stable fingerprint of a model ``state_dict``.

    Traverses ``sorted(state_dict.keys())`` and, per key, hashes the parameter/
    buffer name, its dtype, its shape, and its raw values. Any change to a key
    name, dtype, shape, or a single element produces a different hash.
    """
    h = hashlib.sha256()
    for key in sorted(state_dict.keys()):
        t = state_dict[key]
        h.update(key.encode("utf-8"))
        h.update(b"\x00")
        h.update(str(t.dtype).encode("utf-8"))
        h.update(b"\x00")
        h.update(str(tuple(t.shape)).encode("utf-8"))
        h.update(b"\x00")
        h.update(_tensor_bytes(t))
        h.update(b"\x00")
    return h.hexdigest()


def _update_hash(h: "hashlib._Hash", obj: Any, path: str = "") -> None:
    """Hash an arbitrary nested state structure deterministically."""
    h.update(path.encode("utf-8"))
    h.update(b"\x01")
    if obj is None:
        h.update(b"None")
    elif isinstance(obj, torch.Tensor):
        h.update(b"T")
        h.update(str(obj.dtype).encode("utf-8"))
        h.update(str(tuple(obj.shape)).encode("utf-8"))
        h.update(_tensor_bytes(obj))
    elif isinstance(obj, bool):
        h.update(b"b" + (b"1" if obj else b"0"))
    elif isinstance(obj, int):
        h.update(b"i" + str(obj).encode("utf-8"))
    elif isinstance(obj, float):
        h.update(b"f" + repr(obj).encode("utf-8"))
    elif isinstance(obj, str):
        h.update(b"s" + obj.encode("utf-8"))
    elif isinstance(obj, bytes):
        h.update(b"y" + obj)
    elif isinstance(obj, Mapping):
        h.update(b"m")
        for key in sorted(obj.keys(), key=repr):
            _update_hash(h, obj[key], f"{path}.{key!r}")
    elif isinstance(obj, (list, tuple)):
        h.update(b"l")
        for i, item in enumerate(obj):
            _update_hash(h, item, f"{path}[{i}]")
    else:
        raise CheckpointConsistencyError(
            f"cannot fingerprint {type(obj).__name__} at {path!r}; checkpointed "
            "state must be made of tensors, primitives, lists, tuples and dicts"
        )
    h.update(b"\x02")


def state_sha256(state: Any) -> str:
    """Deterministic fingerprint of a nested state structure."""
    h = hashlib.sha256()
    _update_hash(h, state)
    return h.hexdigest()


def architecture_sha256(config: ModelConfig) -> str:
    """Stable hash of a model architecture (excluding trained values)."""
    return sha256_hex(canonical_json_bytes(model_config_to_dict(config)))


def _cpu_state_dict(model) -> dict:
    """Detached CPU clones of ``model.state_dict()`` (never mutates the model)."""
    return {k: v.detach().clone().cpu() for k, v in model.state_dict().items()}


def _to_cpu(obj: Any) -> Any:
    """Recursively move tensors in a state structure to CPU (detached clones)."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone().cpu()
    if isinstance(obj, Mapping):
        return {k: _to_cpu(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu(v) for v in obj)
    return obj


# ---------------------------------------------------------------------------
# Stage transitions
# ---------------------------------------------------------------------------
def assert_legal_stage_transition(
    spec: ProtocolSpec, from_stage: str, to_stage: str
) -> None:
    """``to_stage`` must be exactly the stage after ``from_stage``.

    Skipping a stage, revisiting an earlier one, or staying put are all rejected:
    the cumulative head width and the seen-class prefix would no longer
    correspond to the checkpoint's parameters.
    """
    expected = spec.next_stage(from_stage)
    if expected is None:
        raise IllegalStageTransition(
            f"stage {from_stage!r} is the last stage of protocol "
            f"{spec.protocol_id!r}; there is nothing to advance to"
        )
    if to_stage != expected:
        raise IllegalStageTransition(
            f"cannot advance from {from_stage!r} to {to_stage!r}; the only legal "
            f"next stage is {expected!r}"
        )


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------
def save_checkpoint(
    path,
    *,
    kind: str,
    model,
    spec: ProtocolSpec,
    current_stage: str,
    model_init_seed: int,
    head_init_seed: Optional[int] = None,
    optimizer=None,
    scheduler=None,
    rng_state: Optional[Dict[str, Any]] = None,
    epoch: Optional[int] = None,
    global_step: Optional[int] = None,
    method_name: str = "none",
    method_state: Optional[Mapping[str, Any]] = None,
    method_state_ref: Optional[Mapping[str, Any]] = None,
    method_runtime_state: Optional[Mapping[str, Any]] = None,
    consolidation_complete: bool = False,
    data_manifest_sha256: Optional[Mapping[str, str]] = None,
    architecture_name: str = DEFAULT_ARCHITECTURE_NAME,
    protocol_path: Optional[str] = None,
    run_provenance: Optional[Mapping[str, Any]] = None,
) -> dict:
    """Write a checkpoint of the given ``kind``.

    Validates that ``model.head.num_classes`` matches
    ``spec.cumulative_head_size(current_stage)`` before writing, so a wrongly
    claimed stage / head-width pair is rejected rather than persisted.

    A ``"resume"`` checkpoint must carry optimizer state, scheduler state, RNG
    state and a ``global_step``; a resume file that silently lacks them would
    restart with a fresh optimizer and a different random stream while claiming
    to continue.

    Everything is stored as detached CPU clones, so the live model, optimizer
    and method state are neither mutated nor moved off their device.
    """
    if kind not in LEGAL_KINDS:
        raise CheckpointFormatError(
            f"unknown checkpoint kind {kind!r}; legal: {sorted(LEGAL_KINDS)}"
        )
    if not isinstance(consolidation_complete, bool) or (consolidation_complete and kind != RESUME_KIND):
        raise CheckpointConsistencyError("only full resume state can mark consolidation complete")
    if method_state is not None and method_state_ref is not None:
        raise CheckpointConsistencyError(
            "a checkpoint carries the method state either inline or by "
            "reference, never both"
        )
    if method_state_ref is not None:
        missing = {"path", "sha256", "version"} - set(method_state_ref)
        if missing:
            raise CheckpointConsistencyError(
                f"method_state_ref is missing {sorted(missing)}"
            )
    if head_init_seed is None:
        head_init_seed = model.config.head_init_seed

    expected = spec.cumulative_head_size(current_stage)
    if model.head.num_classes != expected:
        raise CheckpointConsistencyError(
            f"head size {model.head.num_classes} does not match protocol spec "
            f"stage {current_stage!r} head size {expected}"
        )

    if kind == RESUME_KIND:
        if optimizer is None or scheduler is None:
            raise CheckpointConsistencyError(
                "a resume checkpoint requires both an optimizer and a scheduler"
            )
        if rng_state is None:
            rng_state = capture_rng_state()
        if global_step is None:
            raise CheckpointConsistencyError(
                "a resume checkpoint requires a global_step"
            )

    state_dict = _cpu_state_dict(model)
    config_dict = model_config_to_dict(model.config)
    config_dict["head_init_seed"] = head_init_seed
    stored_config = model_config_from_dict(config_dict)

    method_state_cpu = None if method_state is None else _to_cpu(dict(method_state))

    runtime = None if method_runtime_state is None else _to_cpu(dict(method_runtime_state))
    payload = {
        "consolidation_complete": consolidation_complete,
        "method_runtime_state": runtime,
        "method_runtime_state_sha256": None if runtime is None else state_sha256(runtime),
        "checkpoint_format_version": CHECKPOINT_FORMAT_VERSION,
        "kind": kind,
        "protocol_snapshot": protocol_snapshot(spec),
        "protocol_sha256": protocol_sha256(spec),
        "protocol_id": spec.protocol_id,
        "protocol_version": spec.protocol_version,
        "data_manifest_sha256": dict(
            data_manifest_sha256
            if data_manifest_sha256 is not None
            else spec.data_binding.manifest_sha256
        ),
        "architecture_snapshot": config_dict,
        "architecture_sha256": architecture_sha256(stored_config),
        "architecture_name": architecture_name,
        "model_state_dict": state_dict,
        "model_state_sha256": model_state_sha256(state_dict),
        "model_init_seed": model_init_seed,
        "head_init_seed": head_init_seed,
        "current_stage": current_stage,
        "current_stage_index": spec.stage_index(current_stage),
        "current_head_num_classes": model.head.num_classes,
        "seen_class_indices": list(spec.seen_class_indices(current_stage)),
        "epoch": epoch,
        "global_step": global_step,
        "optimizer_state_dict": (
            None if optimizer is None else _to_cpu(optimizer.state_dict())
        ),
        "scheduler_state": (
            None if scheduler is None else _to_cpu(scheduler.state_dict())
        ),
        "rng_state": None if rng_state is None else _to_cpu(rng_state),
        "method_name": method_name,
        "method_state": method_state_cpu,
        "method_state_sha256": (
            method_state_ref["sha256"]
            if method_state_ref is not None
            else (None if method_state_cpu is None else state_sha256(method_state_cpu))
        ),
        "method_state_ref": (
            None if method_state_ref is None else dict(method_state_ref)
        ),
        "protocol_path": protocol_path,
        "run_provenance": None if run_provenance is None else dict(run_provenance),
    }
    _atomic_save(payload, path)
    return payload


def save_method_state(path, state: Mapping[str, Any]) -> str:
    """Write a method's state to its own file and return its fingerprint.

    A method's serialized state can dwarf the model. At the frozen architecture
    one EWC consolidation entry is 710 MB, so by the third stage the state is
    1.42 GB -- and it changes exactly once per stage, in ``on_stage_end``, while
    the resume checkpoint is written every epoch. Embedding it would rewrite
    that 1.42 GB on every epoch and, worse, add a multi-gigabyte ``torch.save``
    spike to a host that is already holding the model, its gradients, the
    optimizer state and the importance accumulator. That spike is what killed
    the first real-architecture smoke run
    (``docs/migration/smoke_real_architecture.md``).

    So the state goes here instead, and the resume checkpoint references it.
    """
    payload = _to_cpu(dict(state))
    digest = state_sha256(payload)
    _atomic_save({"method_state": payload, "method_state_sha256": digest}, path)
    return digest


def load_method_state(path, *, expected_sha256: str) -> dict:
    """Read a method state file written by :func:`save_method_state`."""
    path = Path(path)
    if not path.exists():
        raise CheckpointConsistencyError(
            f"the checkpoint references a method state at {path}, which does "
            "not exist; the resume checkpoint and its method state file must "
            "be kept together"
        )
    payload = torch.load(str(path), map_location="cpu", weights_only=False)
    if not isinstance(payload, dict) or "method_state" not in payload:
        raise CheckpointFormatError(f"{path} is not a method state file")
    state = payload["method_state"]
    if state_sha256(state) != expected_sha256:
        raise CheckpointIntegrityError(
            f"method state at {path} does not match the fingerprint the "
            "checkpoint recorded (corruption detected)"
        )
    return state


def save_canonical_checkpoint(path, **kwargs) -> dict:
    """Save a stage-boundary canonical checkpoint (no runtime state).

    Runtime arguments are rejected rather than ignored: a canonical checkpoint
    that quietly carried one method's optimizer state would stop being a shared
    fairness anchor.
    """
    for forbidden in (
        "optimizer",
        "scheduler",
        "rng_state",
        "method_state",
        "method_state_ref",
        "method_runtime_state",
    ):
        if kwargs.get(forbidden) is not None:
            raise CheckpointConsistencyError(
                f"a canonical checkpoint must not carry {forbidden!r}; use "
                "save_resume_checkpoint for run state"
            )
    kwargs.pop("optimizer", None)
    kwargs.pop("scheduler", None)
    kwargs.pop("rng_state", None)
    kwargs.pop("method_state", None)
    kwargs.pop("method_state_ref", None)
    return save_checkpoint(path, kind=CANONICAL_KIND, **kwargs)


def save_resume_checkpoint(path, **kwargs) -> dict:
    """Save a resume checkpoint (model + optimizer + scheduler + RNG + method)."""
    return save_checkpoint(path, kind=RESUME_KIND, **kwargs)


# ---------------------------------------------------------------------------
# Load
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class LoadedCheckpoint:
    """A checkpoint restored into memory."""

    model: REMCILModel
    spec: ProtocolSpec
    kind: str
    model_state_sha256: str
    protocol_sha256: str
    architecture_sha256: str
    current_stage: str
    current_stage_index: int
    current_head_num_classes: int
    seen_class_indices: tuple
    model_config: ModelConfig
    model_init_seed: int
    head_init_seed: int
    architecture_name: str
    data_manifest_sha256: Mapping[str, str]
    epoch: Optional[int]
    global_step: Optional[int]
    optimizer_state_dict: Optional[dict]
    scheduler_state: Optional[dict]
    rng_state: Optional[dict]
    method_name: str
    method_state: Optional[dict]
    method_state_sha256: Optional[str]
    method_state_ref: Optional[dict]
    protocol_path: Optional[str]
    run_provenance: Optional[dict] = None
    consolidation_complete: bool = False

    @property
    def is_resume(self) -> bool:
        return self.kind == RESUME_KIND

    def next_stage(self) -> Optional[str]:
        return self.spec.next_stage(self.current_stage)

    def restore_runtime(
        self,
        optimizer=None,
        scheduler=None,
        *,
        restore_rng: bool = True,
    ) -> None:
        """Load the stored runtime state into freshly built objects.

        Call this **after** the model has been moved to its device and the
        optimizer has been constructed from that model's parameters:
        ``Optimizer.load_state_dict`` casts the stored state onto the live
        parameters' device and dtype.
        """
        if optimizer is not None:
            if self.optimizer_state_dict is None:
                raise CheckpointConsistencyError(
                    "this checkpoint carries no optimizer state"
                )
            optimizer.load_state_dict(self.optimizer_state_dict)
        if scheduler is not None:
            if self.scheduler_state is None:
                raise CheckpointConsistencyError(
                    "this checkpoint carries no scheduler state"
                )
            scheduler.load_state_dict(self.scheduler_state)
        if restore_rng:
            restore_rng_state(self.rng_state)


def _merge_runtime(static, runtime):
    """Merge small checkpoint-local state without copying large buffer tensors."""
    result = dict(static)
    for key, value in runtime.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = _merge_runtime(result[key], value)
        else:
            result[key] = value
    return result


def _check_format(payload: dict) -> None:
    if not isinstance(payload, dict):
        raise CheckpointFormatError("checkpoint payload must be a dict")
    missing = _REQUIRED_KEYS - set(payload.keys())
    if missing:
        raise CheckpointFormatError(f"checkpoint missing field(s): {sorted(missing)}")
    version = payload["checkpoint_format_version"]
    if version not in (3, CHECKPOINT_FORMAT_VERSION):
        raise CheckpointFormatError(
            f"unsupported checkpoint_format_version {version!r}; "
            f"supported: {CHECKPOINT_FORMAT_VERSION}"
        )
    if version >= 4 and not {"method_runtime_state", "method_runtime_state_sha256", "consolidation_complete"} <= payload.keys():
        raise CheckpointFormatError("checkpoint missing method runtime state fields")
    complete = payload.get("consolidation_complete", False)
    if not isinstance(complete, bool) or (complete and payload["kind"] != RESUME_KIND):
        raise CheckpointConsistencyError("invalid consolidation_complete marker")
    if payload["kind"] not in LEGAL_KINDS:
        raise CheckpointFormatError(
            f"unknown checkpoint kind {payload['kind']!r}; legal: {sorted(LEGAL_KINDS)}"
        )


def load_checkpoint(
    path,
    expected_spec: Optional[ProtocolSpec] = None,
    map_location="cpu",
    *,
    expected_kind: Optional[str] = None,
    expected_stage: Optional[str] = None,
) -> LoadedCheckpoint:
    """Load a checkpoint and verify its integrity end-to-end.

    Steps: read -> check format version and kind -> verify the protocol hash ->
    (optionally) assert exact equality with ``expected_spec`` -> verify the
    architecture hash -> rebuild the model from the stored architecture and head
    width -> ``strict`` load -> recompute and verify the model-state hash ->
    verify the stage / head-width / seen-prefix consistency -> verify the
    method-state hash.

    ``map_location`` defaults to ``"cpu"``: the caller moves the model to its
    device afterwards, which keeps loading a large checkpoint from allocating
    device memory twice. Restoring optimizer state onto the *live* parameters
    (see :meth:`LoadedCheckpoint.restore_runtime`) handles the device transfer.
    """
    payload = torch.load(str(path), map_location=map_location, weights_only=True)
    _check_format(payload)

    if expected_kind is not None and payload["kind"] != expected_kind:
        raise CheckpointFormatError(
            f"expected a {expected_kind!r} checkpoint, got {payload['kind']!r}"
        )

    snapshot = payload["protocol_snapshot"]
    if sha256_hex(canonical_json_bytes(snapshot)) != payload["protocol_sha256"]:
        raise CheckpointIntegrityError("protocol_sha256 mismatch (corruption detected)")

    try:
        spec = ProtocolSpec.from_dict(snapshot)
    except ProtocolSpecError as exc:
        raise CheckpointFormatError(
            f"the stored protocol snapshot is not a loadable ProtocolSpec: {exc}"
        ) from exc

    if expected_spec is not None and expected_spec != spec:
        raise CheckpointProtocolMismatch(
            "checkpoint protocol snapshot does not match the expected protocol spec"
        )

    config = model_config_from_dict(payload["architecture_snapshot"])
    if architecture_sha256(config) != payload["architecture_sha256"]:
        raise CheckpointIntegrityError(
            "architecture_sha256 mismatch (corruption detected)"
        )

    # Construction initializes every parameter, which draws from the global RNG.
    # Those values are immediately overwritten by the stored state, so they are
    # pure waste -- but the *advance* is not: the only method that loads a model
    # mid-run is LwF, loading its teacher, so without this fork LwF would train
    # from a different global random stream than the other five. Today nothing
    # in training consumes that stream (dropout is 0, no augmentation), so it is
    # invisible; the moment dropout or augmentation is switched on it becomes a
    # silent fairness defect that the degeneracy tests cannot catch, because at
    # lambda_old = 0 LwF never loads a teacher at all.
    #
    # ``models/factory.py`` already forks for exactly this reason.
    with torch.random.fork_rng():
        model = REMCILModel(config, num_classes=payload["current_head_num_classes"])
    # strict load; assign=True preserves the saved dtype without masking any
    # key/shape mismatch. Never strict=False.
    model.load_state_dict(payload["model_state_dict"], strict=True, assign=True)

    if model_state_sha256(model.state_dict()) != payload["model_state_sha256"]:
        raise CheckpointIntegrityError(
            "model_state_sha256 mismatch (corruption detected)"
        )

    stage = payload["current_stage"]
    if stage not in spec.stage_names:
        raise CheckpointConsistencyError(
            f"checkpoint stage {stage!r} is not a stage of the stored protocol"
        )
    if spec.stage_index(stage) != payload["current_stage_index"]:
        raise CheckpointConsistencyError(
            f"stored stage index {payload['current_stage_index']} disagrees with "
            f"the protocol's index for stage {stage!r}"
        )
    if model.head.num_classes != payload["current_head_num_classes"]:
        raise CheckpointConsistencyError(
            f"loaded head size {model.head.num_classes} does not match "
            f"checkpoint current_head_num_classes {payload['current_head_num_classes']}"
        )
    if model.head.num_classes != spec.cumulative_head_size(stage):
        raise CheckpointConsistencyError(
            f"head size {model.head.num_classes} does not match the protocol's "
            f"cumulative head size {spec.cumulative_head_size(stage)} at stage {stage!r}"
        )
    if tuple(payload["seen_class_indices"]) != spec.seen_class_indices(stage):
        raise CheckpointConsistencyError(
            "stored seen_class_indices disagree with the protocol's seen classes "
            f"at stage {stage!r}"
        )

    method_state = payload["method_state"]
    method_state_ref = payload["method_state_ref"]
    if method_state is not None and method_state_ref is not None:
        raise CheckpointConsistencyError(
            "checkpoint carries the method state both inline and by reference"
        )
    if method_state_ref is not None:
        # the state lives in a sibling file, so that a multi-gigabyte state that
        # only changes once per stage is not rewritten every epoch
        method_state = load_method_state(
            Path(path).parent / method_state_ref["path"],
            expected_sha256=method_state_ref["sha256"],
        )
    elif method_state is not None:
        if state_sha256(method_state) != payload["method_state_sha256"]:
            raise CheckpointIntegrityError(
                "method_state_sha256 mismatch (corruption detected)"
            )
    elif payload["method_state_sha256"] is not None:
        raise CheckpointConsistencyError(
            "checkpoint records a method_state_sha256 but carries no method_state"
        )

    runtime = payload.get("method_runtime_state")
    runtime_hash = payload.get("method_runtime_state_sha256")
    if (None if runtime is None else state_sha256(runtime)) != runtime_hash:
        raise CheckpointIntegrityError("method_runtime_state_sha256 mismatch")
    if runtime is not None:
        if payload["kind"] != RESUME_KIND:
            raise CheckpointConsistencyError("canonical cannot carry method runtime state")
        method_state = _merge_runtime(method_state or {}, runtime)

    if payload["kind"] == RESUME_KIND:
        for field in ("optimizer_state_dict", "scheduler_state", "rng_state"):
            if payload[field] is None:
                raise CheckpointConsistencyError(
                    f"a resume checkpoint must carry {field!r}"
                )
        if payload["global_step"] is None:
            raise CheckpointConsistencyError(
                "a resume checkpoint must carry a global_step"
            )

    if expected_stage is not None and stage != expected_stage:
        raise CheckpointConsistencyError(
            f"expected a checkpoint at stage {expected_stage!r}, got {stage!r}"
        )

    return LoadedCheckpoint(
        model=model,
        spec=spec,
        kind=payload["kind"],
        model_state_sha256=payload["model_state_sha256"],
        protocol_sha256=payload["protocol_sha256"],
        architecture_sha256=payload["architecture_sha256"],
        current_stage=stage,
        current_stage_index=payload["current_stage_index"],
        current_head_num_classes=payload["current_head_num_classes"],
        seen_class_indices=tuple(payload["seen_class_indices"]),
        model_config=config,
        model_init_seed=payload["model_init_seed"],
        head_init_seed=payload["head_init_seed"],
        architecture_name=payload["architecture_name"],
        data_manifest_sha256=dict(payload["data_manifest_sha256"]),
        epoch=payload["epoch"],
        global_step=payload["global_step"],
        optimizer_state_dict=payload["optimizer_state_dict"],
        scheduler_state=payload["scheduler_state"],
        rng_state=payload["rng_state"],
        method_name=payload["method_name"],
        method_state=method_state,
        method_state_sha256=payload["method_state_sha256"],
        method_state_ref=method_state_ref,
        protocol_path=payload.get("protocol_path"),
        run_provenance=payload.get("run_provenance"),
        consolidation_complete=payload.get("consolidation_complete", False),
    )


def load_canonical_checkpoint(
    path,
    expected_spec: Optional[ProtocolSpec] = None,
    map_location="cpu",
    *,
    expected_stage: Optional[str] = None,
) -> LoadedCheckpoint:
    """Load a checkpoint, requiring ``kind == "canonical"``."""
    return load_checkpoint(
        path,
        expected_spec,
        map_location,
        expected_kind=CANONICAL_KIND,
        expected_stage=expected_stage,
    )


def load_for_stage(
    path,
    spec: ProtocolSpec,
    target_stage: str,
    map_location="cpu",
) -> LoadedCheckpoint:
    """Load a checkpoint that is legally one stage before ``target_stage``.

    This is the trusted entry point every method's stage runner must use: it
    loads from a path, verifies every hash itself, and rejects an illegal stage
    jump. A method that instead accepted a caller-supplied model object plus a
    caller-supplied hash could not prove anything about where its weights came
    from.
    """
    loaded = load_checkpoint(path, spec, map_location)
    assert_legal_stage_transition(spec, loaded.current_stage, target_stage)
    return loaded


def _atomic_save(payload, path):
    """Publish only complete checkpoint files; retain the last good one on error."""
    import os
    import tempfile

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            torch.save(payload, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)
