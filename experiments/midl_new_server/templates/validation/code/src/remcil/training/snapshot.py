"""A frozen model snapshot loaded from a canonical checkpoint.

Mechanism-free: this says how to obtain a *provably unchanging* copy of an
earlier stage's model. It says nothing about what a method does with one --
distillation, pseudo-labelling and feature matching are all method decisions.

It exists in the core because "the teacher is the previous stage's canonical
checkpoint" is a protocol-level statement, and because the three guarantees a
frozen copy needs are easy to get subtly wrong:

* it is a **separate object**, loaded from the checkpoint file, never an alias
  of or a shallow copy of the learner;
* every parameter has ``requires_grad = False`` and the module is in ``eval``
  mode, so it cannot be trained by accident and its normalization layers do not
  drift;
* its ``model_state_sha256`` is recorded at load time and can be re-verified at
  any point, so "the teacher did not change during the stage" is a checkable
  claim rather than a comment.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch

from remcil.protocol import ProtocolSpec
from remcil.training.checkpoint import (
    CheckpointConsistencyError,
    load_checkpoint,
    model_state_sha256,
)


class SnapshotError(RuntimeError):
    """Raised when a frozen snapshot violates its contract."""


@dataclass(frozen=True)
class FrozenSnapshot:
    """An earlier stage's model, frozen in eval mode."""

    model: object
    stage: str
    model_state_sha256: str
    head_num_classes: int
    seen_class_indices: tuple

    @property
    def num_seen_classes(self) -> int:
        return len(self.seen_class_indices)

    def verify_unchanged(self) -> str:
        """Recompute the fingerprint and require it to match the load-time one."""
        current = model_state_sha256(self.model.state_dict())
        if current != self.model_state_sha256:
            raise SnapshotError(
                f"frozen snapshot of stage {self.stage!r} changed: "
                f"{self.model_state_sha256} -> {current}"
            )
        return current

    def verify_frozen(self) -> None:
        """Require eval mode and no trainable parameters."""
        if self.model.training:
            raise SnapshotError(
                f"frozen snapshot of stage {self.stage!r} is in train mode"
            )
        trainable = [
            name for name, p in self.model.named_parameters() if p.requires_grad
        ]
        if trainable:
            raise SnapshotError(
                f"frozen snapshot of stage {self.stage!r} has trainable "
                f"parameter(s): {trainable[:5]}"
            )

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        """Snapshot logits for ``x``, detached and outside the caller's graph.

        Always runs under ``no_grad`` in ``eval`` mode, so a method cannot
        accidentally backpropagate into the snapshot or update its statistics.
        """
        self.model.eval()
        with torch.no_grad():
            return self.model(x)

    def to(self, device) -> "FrozenSnapshot":
        """Move the snapshot to ``device`` (its fingerprint is device-agnostic)."""
        self.model.to(device=device)
        return self


def load_frozen_snapshot(
    path,
    spec: ProtocolSpec,
    *,
    expected_stage: Optional[str] = None,
    device=None,
) -> FrozenSnapshot:
    """Load a canonical checkpoint as a frozen snapshot.

    The checkpoint is verified end-to-end by ``load_checkpoint`` (protocol hash,
    architecture hash, model-state hash, stage/head consistency) before being
    frozen, so a snapshot's provenance is established from the file rather than
    supplied by the caller.
    """
    loaded = load_checkpoint(str(path), spec, expected_stage=expected_stage)
    model = loaded.model
    if device is not None:
        model = model.to(device=device)
    model.eval()
    model.requires_grad_(False)

    if loaded.model.head.num_classes != spec.cumulative_head_size(loaded.current_stage):
        raise CheckpointConsistencyError(
            "snapshot head width disagrees with the protocol at its own stage"
        )

    snapshot = FrozenSnapshot(
        model=model,
        stage=loaded.current_stage,
        model_state_sha256=loaded.model_state_sha256,
        head_num_classes=loaded.current_head_num_classes,
        seen_class_indices=loaded.seen_class_indices,
    )
    snapshot.verify_frozen()
    return snapshot
