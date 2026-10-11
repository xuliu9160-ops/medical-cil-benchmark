"""The device contract.

Exactly one rule, applied in exactly one place: **every tensor a step will
consume is moved to the model's device (and, for floating tensors, the model's
dtype) before the first forward of that step.** Nothing downstream of the move
may assume a device, and nothing may move only part of a batch.

The audit that motivated this module found the previous failure mode: replay
*images* were moved but their ``target`` / ``valid_label_mask`` were not, so the
loss crashed on device mismatch the moment training left the CPU. Moving one
tensor at a time is therefore forbidden; move a ``SourceBatch`` (or a
``MixedStageBatch``) as a unit.

Dtype rules
-----------

* ``x``      -> model device, model floating dtype.
* ``target`` -> model device, model floating dtype (it feeds BCE-with-logits).
* ``valid_label_mask`` -> model device, dtype stays ``torch.bool``.
* stored logits and other float side-channels -> model device, model dtype.
* provenance -> untouched (plain Python objects, never on a device).
"""

from __future__ import annotations

from dataclasses import replace as _dataclass_replace
from typing import Iterable, Optional, Tuple

import torch

from remcil.data.batch import (
    BatchContractError,
    MixedStageBatch,
    SourceBatch,
)
from remcil.memory.reservoir import MemoryBatch


class DeviceContractError(RuntimeError):
    """Raised when a tensor a step is about to consume is on the wrong device."""


def model_device(model) -> torch.device:
    """The device of the model's parameters (asserted to be unique)."""
    devices = {p.device for p in model.parameters()}
    devices |= {b.device for b in model.buffers()}
    if len(devices) == 0:
        raise DeviceContractError("model has no parameters or buffers")
    if len(devices) > 1:
        raise DeviceContractError(
            f"model parameters span multiple devices: {sorted(str(d) for d in devices)}"
        )
    return next(iter(devices))


def model_dtype(model) -> torch.dtype:
    """The floating dtype of the model's parameters (asserted to be unique)."""
    dtypes = {p.dtype for p in model.parameters() if torch.is_floating_point(p)}
    if len(dtypes) == 0:
        raise DeviceContractError("model has no floating-point parameters")
    if len(dtypes) > 1:
        raise DeviceContractError(
            f"model parameters span multiple floating dtypes: "
            f"{sorted(str(d) for d in dtypes)}"
        )
    return next(iter(dtypes))


def move_tensor(
    tensor: torch.Tensor,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> torch.Tensor:
    """Move a tensor to ``device``; cast only if it is floating and ``dtype`` given."""
    if dtype is not None and torch.is_floating_point(tensor):
        return tensor.to(device=device, dtype=dtype)
    return tensor.to(device=device)


def move_source_batch(
    batch: SourceBatch,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> SourceBatch:
    """Move every tensor of a :class:`SourceBatch` as a unit."""
    if not isinstance(batch, SourceBatch):
        raise BatchContractError(f"expected a SourceBatch, got {type(batch).__name__}")
    return batch.replace_tensors(
        x=move_tensor(batch.x, device, dtype),
        target=move_tensor(batch.target, device, dtype),
        valid_label_mask=batch.valid_label_mask.to(device=device),
    )


def move_mixed_batch(
    mixed: MixedStageBatch,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> MixedStageBatch:
    """Move every source batch of a :class:`MixedStageBatch` as a unit."""
    return MixedStageBatch(
        items=tuple(
            (name, move_source_batch(batch, device, dtype))
            for name, batch in mixed.items
        )
    )


def move_memory_batch(
    batch: MemoryBatch,
    device: torch.device,
    dtype: Optional[torch.dtype] = None,
) -> MemoryBatch:
    """Move every tensor of a :class:`MemoryBatch` as a unit, payload included.

    A memory is CPU-canonical, so a replayed group always needs moving. The
    payload -- stored logits and their validity mask, for a dark-replay method --
    is moved with the same rule as the rest: floating tensors are cast, a bool
    mask keeps its dtype. The retired implementation moved the replayed image
    and left its target, mask and stored logits behind, which is invisible on
    CPU and fatal on an accelerator.
    """
    if not isinstance(batch, MemoryBatch):
        raise BatchContractError(f"expected a MemoryBatch, got {type(batch).__name__}")
    return _dataclass_replace(
        batch,
        x=move_tensor(batch.x, device, dtype),
        target=move_tensor(batch.target, device, dtype),
        valid_label_mask=batch.valid_label_mask.to(device=device),
        payload={
            key: move_tensor(tensor, device, dtype)
            for key, tensor in batch.payload.items()
        },
    )


def to_model(model, obj):
    """Move ``obj`` onto ``model``'s device/dtype.

    Accepts a :class:`SourceBatch`, a :class:`MixedStageBatch`, a
    :class:`~remcil.memory.reservoir.MemoryBatch`, a
    :class:`~remcil.memory.reservoir.MemoryDraw`, or a bare tensor. This is the
    single entry point a training step should use.
    """
    from remcil.memory.reservoir import MemoryDraw

    device = model_device(model)
    dtype = model_dtype(model)
    if isinstance(obj, MixedStageBatch):
        return move_mixed_batch(obj, device, dtype)
    if isinstance(obj, SourceBatch):
        return move_source_batch(obj, device, dtype)
    if isinstance(obj, MemoryDraw):
        return MemoryDraw(
            stream=obj.stream,
            groups=tuple(move_memory_batch(g, device, dtype) for g in obj.groups),
        )
    if isinstance(obj, MemoryBatch):
        return move_memory_batch(obj, device, dtype)
    if isinstance(obj, torch.Tensor):
        return move_tensor(obj, device, dtype)
    raise TypeError(
        f"to_model cannot move {type(obj).__name__}; expected SourceBatch, "
        "MixedStageBatch, MemoryBatch, MemoryDraw or Tensor"
    )


# ---------------------------------------------------------------------------
# Assertions (used by tests and by the runner's preflight)
# ---------------------------------------------------------------------------
def _iter_batch_tensors(obj) -> Iterable[Tuple[str, torch.Tensor]]:
    if isinstance(obj, MixedStageBatch):
        for name, batch in obj.items:
            for field, tensor in _iter_batch_tensors(batch):
                yield f"{name}.{field}", tensor
    elif isinstance(obj, SourceBatch):
        yield "x", obj.x
        yield "target", obj.target
        yield "valid_label_mask", obj.valid_label_mask
    elif isinstance(obj, MemoryBatch):
        yield "x", obj.x
        yield "target", obj.target
        yield "valid_label_mask", obj.valid_label_mask
        for key, tensor in obj.payload.items():
            yield f"payload[{key!r}]", tensor
    elif isinstance(obj, torch.Tensor):
        yield "tensor", obj
    else:
        raise TypeError(f"cannot inspect {type(obj).__name__} for device assertions")


def assert_on_device(obj, device: torch.device, what: str = "batch") -> None:
    """Every tensor in ``obj`` must live on ``device``."""
    device = torch.device(device)
    for field, tensor in _iter_batch_tensors(obj):
        if tensor.device.type != device.type or (
            device.index is not None and tensor.device.index != device.index
        ):
            raise DeviceContractError(
                f"{what}.{field} is on {tensor.device} but the model is on {device}"
            )


def assert_batch_ready(model, obj, what: str = "batch") -> None:
    """Assert ``obj`` is on the model's device with the model's floating dtype."""
    device = model_device(model)
    dtype = model_dtype(model)
    assert_on_device(obj, device, what)
    for field, tensor in _iter_batch_tensors(obj):
        if torch.is_floating_point(tensor) and tensor.dtype != dtype:
            raise DeviceContractError(
                f"{what}.{field} has dtype {tensor.dtype} but the model uses {dtype}"
            )
        if field.endswith("valid_label_mask") and tensor.dtype != torch.bool:
            raise DeviceContractError(
                f"{what}.{field} must stay torch.bool, got {tensor.dtype}"
            )
