"""The method-adapter interface every baseline plugs into.

A baseline never writes its own stage loop. The shared runner owns the loop --
stage order, head expansion, optimizer/scheduler construction, the number of
optimizer steps, checkpointing and evaluation -- and calls a *method adapter* at
six fixed points:

============================  ==============================================
``on_stage_start(ctx)``       after the head has been expanded and the fresh
                              optimizer/scheduler exist, before the first step
``extra_loss(model, cur)``    inside the step, before the single ``backward()``
``post_step(model, cur)``     inside the step, after ``optimizer.step()``
``on_epoch_end(ctx, epoch)``  after each epoch
``on_stage_end(ctx)``         after the last epoch, before the stage's
                              canonical checkpoint is written
``state_dict`` /              the method's own resume state
``load_state_dict``
============================  ==============================================

Fixing the call sites here is what makes the benchmark comparable: every method
sees the same current-stage data in the same order, performs the same number of
optimizer steps, and can only differ in what it adds to the objective and what
it remembers.

``NullMethod`` is the no-op adapter. It is *not* the Vanilla baseline -- Vanilla
is a documented control condition with its own module and its own report -- but
Vanilla's mechanism is exactly "no mechanism", so the two coincide numerically
and ``NullMethod`` is what the core's own tests train with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, Optional

import torch

if TYPE_CHECKING:  # pragma: no cover
    from remcil.training.engine import CurrentTaskLoss
    from remcil.training.runner import StageContext


class MethodAdapter:
    """Base class for a continual-learning method.

    Every hook has a safe default, so a method only overrides what it actually
    changes.
    """

    #: short identifier recorded in every checkpoint and report
    name: str = "method"

    # -- lifecycle --------------------------------------------------------
    def on_stage_start(self, ctx: "StageContext") -> None:
        """Called once per stage, after head expansion and optimizer creation."""

    def on_epoch_end(self, ctx: "StageContext", epoch: int) -> None:
        """Called after each completed epoch."""

    def on_stage_end(self, ctx: "StageContext") -> None:
        """Called once per stage, before the canonical checkpoint is written."""

    def before_step(self, model) -> None:
        """Optional analytic head update before current supervised forward."""

    def after_backward(self, model):
        """Optional deterministic feature VJP after supervision, before ONE optimizer step.

        The current runner is FP32 (AMP disabled). Return a detached objective
        value for accounting. Adapters must not step optimizer or scheduler.
        """
        return None

    # -- step hooks -------------------------------------------------------
    def extra_loss(self, model, current: "CurrentTaskLoss") -> Optional[torch.Tensor]:
        """An additional scalar differentiable term, or ``None``.

        May run additional forwards (replay, teacher, penalty). It must not call
        ``backward()`` or ``optimizer.step()``: the runner performs exactly one
        of each per logical step.
        """
        return None

    def post_step(self, model, current: "CurrentTaskLoss") -> None:
        """Called after ``optimizer.step()``.

        This is where a memory writes its entries, so that stored
        encounter-time logits are always pre-update while the write is always
        post-update.
        """

    # -- provenance -------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        """Machine-checkable description recorded in the run manifest.

        The five mechanism flags are what make a results table auditable: a
        reader (or a CI check) can verify from the artifacts that the method
        labelled "no replay" really never read stored samples, instead of
        trusting the label. Subclasses override the flags they turn on and add
        their own hyperparameters under ``hyperparameters``.
        """
        return {
            "name": self.name,
            "uses_replay": False,
            "uses_teacher": False,
            "uses_parameter_importance": False,
            "uses_stored_logits": False,
            "uses_current_data_only": True,
            "hyperparameters": {},
        }

    # -- resume -----------------------------------------------------------
    def state_version(self) -> Optional[int]:
        """A cheap counter for changes to ``checkpoint_state_dict()`` only.

        The runner writes a resume checkpoint every epoch. A method whose state
        is small can ignore this hook: returning ``None`` means "I do not track
        it", and the runner then embeds the state in every checkpoint, which is
        the original behaviour.

        A method whose state is *large* should track it. At the frozen
        architecture one EWC consolidation entry is 710 MB and the state changes
        exactly once per stage, so embedding it rewrites gigabytes every epoch
        for nothing. When this returns an integer, the runner writes the state
        to its own file only when the number changes, and the resume checkpoint
        references that file by hash.

        The number need only *change*; it is not required to be sequential, and
        it is never compared across processes.
        """
        return None

    def checkpoint_state_dict(self) -> Optional[Dict[str, Any]]:
        """Large versioned state; dynamic fields may be supplied separately."""
        return self.state_dict()

    def checkpoint_runtime_state_dict(self) -> Optional[Dict[str, Any]]:
        """Small fresh overlay, saved with EVERY recovery checkpoint.

        Nested dictionaries are merged with the versioned state on load, before
        calling load_state_dict. Never put large replay tensors in this hook.
        """
        return None

    def state_dict(self) -> Optional[Dict[str, Any]]:
        """The method's resume state, or ``None`` if it has none."""
        return None

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        """Restore state produced by :meth:`state_dict`."""
        if state:
            raise NotImplementedError(
                f"{type(self).__name__} received method state but cannot restore it"
            )


class NullMethod(MethodAdapter):
    """A method with no anti-forgetting mechanism at all.

    No replay, no teacher, no importance, no stored logits -- the objective is
    exactly the shared current-task loss. Used by the core's own tests and as
    the degeneracy target every regularization method must reproduce at
    ``lambda = 0`` (and every memory method at empty memory).
    """

    name = "null"

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if state:
            raise ValueError("NullMethod has no state to restore")
