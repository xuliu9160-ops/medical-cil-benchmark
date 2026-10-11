"""The shared mixed-dimensional training engine.

One logical training step is defined once, here, and every baseline uses it:

1. ``model.train()``; ``optimizer.zero_grad()``
2. move the whole :class:`MixedStageBatch` to the model's device/dtype
3. (optional) verify the batch against the protocol's supervision scope
4. for each declared source, **in protocol order**: one forward, one masked BCE
5. combine with the protocol's fixed per-source weights -> ``L_current``
6. (optional) a method-specific additional differentiable term
7. **exactly one** ``backward()``
8. **exactly one** ``optimizer.step()``
9. (optional) a method-specific post-update hook

Steps 7 and 8 happening exactly once, and the current-data forward count being
identical for every method, are the fairness invariants of the benchmark. They
are enforced here rather than re-implemented per method.

The engine receives no task id, stage id, or dataset id in its forward path: the
model is always called as ``model(batch.x)``, and tokenizer routing is decided
solely by ``x.ndim``. ``stage`` is accepted only as an optional *audit* argument
for the supervision-scope guard, and never reaches the model.

Degenerate sources
------------------

A source's micro-batch can legitimately contain zero valid labels -- for
example a native-2D micro-batch at a stage where that source supervises a single
label whose annotations are all uncertain. The benchmark rule is:

* that source's loss is recorded as ``0`` and **excluded** from the weighted sum
  (the remaining weights are *not* renormalized, so the surviving source is not
  silently upweighted relative to a normal step);
* the forward still happens, so the per-source forward count is constant;
* the step still performs exactly one backward and one optimizer step;
* the step is recorded as source-degenerate for auditing.

A step in which *every* source is degenerate carries no supervision at all and
is a data-pipeline error, so it raises.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Optional, Tuple

import torch

from remcil.data.batch import (
    MixedStageBatch,
    assert_current_mixed_batch,
    prefix_slice_labels,
)
from remcil.losses.masked_bce import masked_bce_with_logits
from remcil.protocol import ProtocolSpec
from remcil.training.device import assert_batch_ready, to_model


class EngineError(RuntimeError):
    """Raised when a training step violates the shared step contract."""


# ---------------------------------------------------------------------------
# Results
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SourceLossResult:
    """Detached summary of one source's contribution to one step."""

    source: str
    weight: float
    loss: Optional[float]  # None when the source was degenerate
    num_valid_labels: int
    batch_size: int
    degenerate: bool
    zero_supervision_samples: int = 0

    @property
    def weighted_loss(self) -> float:
        return 0.0 if self.loss is None else self.weight * self.loss


@dataclass
class CurrentTaskLoss:
    """The differentiable current-task loss plus everything a method may need.

    ``logits`` holds the raw, graph-attached per-source logits produced by the
    current forwards. A method that must capture encounter-time, pre-update
    outputs (DER++) reads them from here and detaches them; it never runs an
    extra forward for that purpose.
    """

    total: torch.Tensor
    per_source: Tuple[SourceLossResult, ...]
    logits: Tuple[Tuple[str, torch.Tensor], ...]
    batch: MixedStageBatch
    head_size: int

    def source_logits(self, source: str) -> torch.Tensor:
        for name, tensor in self.logits:
            if name == source:
                return tensor
        raise KeyError(f"no logits recorded for source {source!r}")

    @property
    def total_valid_labels(self) -> int:
        return sum(r.num_valid_labels for r in self.per_source)

    @property
    def degenerate_sources(self) -> Tuple[str, ...]:
        return tuple(r.source for r in self.per_source if r.degenerate)

    @property
    def detached_total(self) -> float:
        return float(self.total.detach().item())


@dataclass(frozen=True)
class StepResult:
    """Detached summary of one logical training step."""

    loss: float  # the objective that was actually backwarded
    current_loss: float  # the protocol-weighted current-task loss alone
    extra_loss: Optional[float]  # the method-specific term, if any
    per_source: Tuple[SourceLossResult, ...]
    degenerate_sources: Tuple[str, ...]
    total_valid_labels: int
    current_forward_count: int
    num_backward: int
    num_optimizer_steps: int

    @property
    def total_batch_size(self) -> int:
        return sum(r.batch_size for r in self.per_source)


@dataclass(frozen=True)
class EpochSummary:
    """Aggregated summary of one epoch of logical steps."""

    objective_mean: float  # mean over steps of the backwarded objective
    current_loss_mean: float
    per_source_loss_mean: Tuple[Tuple[str, Optional[float]], ...]
    num_steps: int
    num_samples: int
    total_valid_labels: int
    degenerate_step_count: Tuple[Tuple[str, int], ...]
    num_backward: int
    num_optimizer_steps: int
    #: mean of the method's own term over the steps that had one, or ``None``
    extra_loss_mean: Optional[float] = None
    #: how many steps contributed a method term at all
    num_steps_with_extra: int = 0
    per_source_sample_exposures: Tuple[Tuple[str, int], ...] = ()
    per_source_unique_samples: Tuple[Tuple[str, int], ...] = ()
    per_source_unique_patients: Tuple[Tuple[str, int], ...] = ()
    per_source_zero_supervision_presentations: Tuple[Tuple[str, int], ...] = ()
    per_source_valid_label_decisions: Tuple[Tuple[str, int], ...] = ()

    @property
    def regularization_ratio(self) -> Optional[float]:
        """``extra_loss_mean / current_loss_mean``, or ``None``.

        This is the number that says whether a method's hyperparameter is on a
        sane scale, and it is reported because leaving it underived once let a
        four-order-of-magnitude problem sit unnoticed behind a green test suite:
        EWC at its shipped ``lambda = 1`` contributed ~1e-4 of the current loss
        while LwF contributed ~1.1 (D-D12). Every mechanism was "working" in the
        sense the degeneracy tests check, and the main table would still have
        been wrong.
        """
        if self.extra_loss_mean is None or not self.current_loss_mean:
            return None
        return self.extra_loss_mean / self.current_loss_mean


# ---------------------------------------------------------------------------
# Current-task loss
# ---------------------------------------------------------------------------
def compute_current_task_loss(
    model,
    mixed_batch: MixedStageBatch,
    spec: ProtocolSpec,
) -> CurrentTaskLoss:
    """One forward per source, one masked BCE per source, one weighted sum.

    The batch must already be on the model's device (call
    :func:`remcil.training.device.to_model` first); this is asserted rather than
    silently fixed, so a missing move is a loud error instead of a hidden copy.
    """
    assert_batch_ready(model, mixed_batch, "mixed_batch")

    results: List[SourceLossResult] = []
    logits_by_source: List[Tuple[str, torch.Tensor]] = []
    total: Optional[torch.Tensor] = None
    head_size: Optional[int] = None

    for source, batch in mixed_batch:
        weight = (batch.batch_size / sum(b.batch_size for _,b in mixed_batch)
                  if spec.source_sampling.exposure_by_stage else spec.source_sampling.weight(source))
        chunk = getattr(model, "_current_microbatch_size", {}).get(source, batch.batch_size)
        if batch.batch_size > chunk:
            from torch.utils.checkpoint import checkpoint
            logits = torch.cat([checkpoint(model, x, use_reentrant=False, preserve_rng_state=True)
                                for x in batch.x.split(chunk)], dim=0)
        else:
            logits = model(batch.x)
        logits_by_source.append((source, logits))
        if head_size is None:
            head_size = int(logits.shape[1])
        elif int(logits.shape[1]) != head_size:
            raise EngineError(
                "the shared head produced different widths for two sources: "
                f"{head_size} vs {int(logits.shape[1])}"
            )

        target, mask = prefix_slice_labels(
            batch.target, batch.valid_label_mask, int(logits.shape[1])
        )
        num_valid = int(mask.sum().item())
        num_zero = int((~mask.any(dim=1)).sum().item())
        if num_valid == 0:
            results.append(
                SourceLossResult(
                    source=source,
                    weight=weight,
                    loss=None,
                    num_valid_labels=0,
                    batch_size=batch.batch_size,
                    degenerate=True,
                    zero_supervision_samples=num_zero,
                )
            )
            continue

        loss = masked_bce_with_logits(logits, target, mask)
        contribution = weight * loss
        total = contribution if total is None else total + contribution
        results.append(
            SourceLossResult(
                source=source,
                weight=weight,
                loss=float(loss.detach().item()),
                num_valid_labels=num_valid,
                batch_size=batch.batch_size,
                degenerate=False,
                zero_supervision_samples=num_zero,
            )
        )

    if total is None:
        raise EngineError(
            "every source in this logical step had zero valid labels; a step "
            "with no supervision at all is a data-pipeline error"
        )
    assert head_size is not None

    return CurrentTaskLoss(
        total=total,
        per_source=tuple(results),
        logits=tuple(logits_by_source),
        batch=mixed_batch,
        head_size=head_size,
    )


# ---------------------------------------------------------------------------
# Step / epoch
# ---------------------------------------------------------------------------
ExtraLossFn = Callable[[object, CurrentTaskLoss], Optional[torch.Tensor]]
PostStepFn = Callable[[object, CurrentTaskLoss], None]


def mixed_train_step(
    model,
    mixed_batch: MixedStageBatch,
    optimizer,
    spec: ProtocolSpec,
    *,
    stage: Optional[str] = None,
    extra_loss_fn: Optional[ExtraLossFn] = None,
    post_step_fn: Optional[PostStepFn] = None,
    step_adapter=None,
) -> StepResult:
    """Run one logical training step (see the module docstring for the order).

    ``stage``, when given, enables the shared supervision-scope guard: every
    valid label in every source batch must lie inside that ``(stage, source)``
    scope. It is an audit input only and never reaches ``model.forward``.

    ``extra_loss_fn(model, current)`` may run additional forwards (replay,
    teacher, penalty) and returns one differentiable tensor to add to the
    objective, or ``None``. ``post_step_fn(model, current)`` runs after
    ``optimizer.step()`` -- that is where a reservoir insertion belongs, so that
    stored encounter-time logits are always pre-update while the memory write is
    always post-update.
    """
    model.train()
    optimizer.zero_grad(set_to_none=True)
    if step_adapter is not None:
        step_adapter.before_step(model)

    mixed_batch = to_model(model, mixed_batch)
    if stage is not None:
        assert_current_mixed_batch(spec, mixed_batch, stage)

    current = compute_current_task_loss(model, mixed_batch, spec)
    current_value = current.detached_total

    total = current.total
    extra_value: Optional[float] = None
    if extra_loss_fn is not None:
        extra = extra_loss_fn(model, current)
        if extra is not None:
            if not isinstance(extra, torch.Tensor):
                raise EngineError("extra_loss_fn must return a tensor or None")
            if extra.ndim != 0:
                raise EngineError("extra_loss_fn must return a scalar tensor")
            total = total + extra
            extra_value = float(extra.detach().item())

    total.backward()
    deferred_value = None
    if step_adapter is not None:
        deferred_value = step_adapter.after_backward(model)
        if deferred_value is not None:
            extra_value = (extra_value or 0.0) + deferred_value
    optimizer.step()

    if post_step_fn is not None:
        post_step_fn(model, current)

    return StepResult(
        loss=float(total.detach().item()) + (deferred_value or 0.0),
        current_loss=current_value,
        extra_loss=extra_value,
        per_source=current.per_source,
        degenerate_sources=current.degenerate_sources,
        total_valid_labels=current.total_valid_labels,
        current_forward_count=len(current.logits),
        num_backward=1,
        num_optimizer_steps=1,
    )


def mixed_train_epoch(
    model,
    loader,
    optimizer,
    spec: ProtocolSpec,
    *,
    scheduler=None,
    stage: Optional[str] = None,
    extra_loss_fn: Optional[ExtraLossFn] = None,
    post_step_fn: Optional[PostStepFn] = None,
    step_adapter=None,
) -> EpochSummary:
    """Run one epoch of logical steps over a mixed-batch loader.

    The scheduler is stepped once per optimizer update, never once per epoch.
    """
    objective_sum = 0.0
    current_sum = 0.0
    per_source_numerator = {name: 0.0 for name in spec.source_names}
    per_source_valid = {name: 0 for name in spec.source_names}
    per_source_exposures = {name: 0 for name in spec.source_names}
    per_source_zero = {name: 0 for name in spec.source_names}
    sample_sets = {name:set() for name in spec.source_names}
    patient_sets = {name:set() for name in spec.source_names}
    degenerate_counts = {name: 0 for name in spec.source_names}
    num_steps = 0
    num_samples = 0
    total_valid = 0
    extra_sum = 0.0
    num_extra = 0

    for mixed_batch in loader:
        for g,batch in mixed_batch:
            sample_sets[g].update(batch.provenance.sample_id)
            patient_sets[g].update(batch.provenance.patient_id)
        result = mixed_train_step(
            model,
            mixed_batch,
            optimizer,
            spec,
            stage=stage,
            extra_loss_fn=extra_loss_fn,
            post_step_fn=post_step_fn,
            step_adapter=step_adapter,
        )
        objective_sum += result.loss
        current_sum += result.current_loss
        if result.extra_loss is not None:
            extra_sum += result.extra_loss
            num_extra += 1
        num_steps += 1
        num_samples += result.total_batch_size
        total_valid += result.total_valid_labels
        for r in result.per_source:
            per_source_exposures[r.source] += r.batch_size
            per_source_zero[r.source] += r.zero_supervision_samples
            if r.degenerate:
                degenerate_counts[r.source] += 1
            else:
                per_source_numerator[r.source] += r.loss * r.num_valid_labels
                per_source_valid[r.source] += r.num_valid_labels
        if scheduler is not None:
            scheduler.step()

    if num_steps == 0:
        raise EngineError("cannot aggregate an epoch over an empty loader")

    per_source_mean: List[Tuple[str, Optional[float]]] = []
    for name in spec.source_names:
        n = per_source_valid[name]
        per_source_mean.append(
            (name, per_source_numerator[name] / n if n > 0 else None)
        )

    return EpochSummary(
        objective_mean=objective_sum / num_steps,
        current_loss_mean=current_sum / num_steps,
        per_source_loss_mean=tuple(per_source_mean),
        num_steps=num_steps,
        num_samples=num_samples,
        total_valid_labels=total_valid,
        degenerate_step_count=tuple(
            (name, degenerate_counts[name]) for name in spec.source_names
        ),
        extra_loss_mean=(extra_sum / num_extra) if num_extra else None,
        num_steps_with_extra=num_extra,
        per_source_sample_exposures=tuple(per_source_exposures.items()),
        per_source_zero_supervision_presentations=tuple(per_source_zero.items()),
        per_source_valid_label_decisions=tuple(per_source_valid.items()),
        per_source_unique_samples=tuple((g,len(v)) for g,v in sample_sets.items()),
        per_source_unique_patients=tuple((g,len(v)) for g,v in patient_sets.items()),
        num_backward=num_steps,
        num_optimizer_steps=num_steps,
    )
