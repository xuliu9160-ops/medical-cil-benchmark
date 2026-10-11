"""The per-sample gradient loop shared by importance estimators.

EWC and MAS estimate different quantities from different scalars, but they share
one loop, and it is a loop with two easy and consequential mistakes:

**Squaring the mean instead of meaning the square.** The empirical diagonal
Fisher is ``mean_n (g_n)^2``, not ``(mean_n g_n)^2``. Computing one gradient over
a batch and squaring it gives the second, which is a different and much smaller
quantity. Doing the accumulation once, here, makes that a property of tested
shared code rather than of two independent re-derivations.

**Per-sample really meaning per-sample.** MAS's own accumulating entry point
(``MAS_Omega_Acuumelation``) defaults to ``b1=True``, i.e.
``update_batch_size = 1`` -- "to mimic the online setting", in the author's
words. So both estimators want one backward per sample, not one per batch.

A parameter that a particular sample never touches -- the 3D tokenizer on a 2D
sample -- receives ``None`` from autograd and contributes exactly zero. That is
the correct behaviour, not a special case: a dimension-specific tokenizer gets
importance only from samples of its own dimension.

This loop never steps an optimizer and never mutates the model: it restores the
model's train/eval mode, leaves ``.grad`` untouched (it uses
``torch.autograd.grad``), and a test asserts the model's fingerprint is
unchanged afterwards.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, Optional

import torch


PROGRESS_CALLBACK = None

class EstimationError(RuntimeError):
    """Raised when a per-sample estimation pass violates its contract."""


def square_transform(grad: torch.Tensor) -> torch.Tensor:
    """``g -> g^2`` (the empirical diagonal Fisher's accumulator)."""
    return grad.pow(2)


def abs_transform(grad: torch.Tensor) -> torch.Tensor:
    """``g -> |g|`` (MAS's accumulator)."""
    return grad.abs()


@dataclass(frozen=True)
class PerSampleGradientResult:
    """An importance accumulator plus the accounting a run report needs."""

    values: Dict[str, torch.Tensor]
    num_samples: int
    num_forwards: int
    num_gradient_evaluations: int
    num_skipped: int
    num_batches: int

    @property
    def num_elements(self) -> int:
        return sum(int(t.numel()) for t in self.values.values())


#: ``scalar_fn(logits, batch, index) -> scalar tensor | None``
ScalarFn = Callable[[torch.Tensor, Any, int], Optional[torch.Tensor]]


def accumulate_per_sample_gradients(
    model,
    batches: Iterable[Any],
    *,
    scalar_fn: ScalarFn,
    transform: Callable[[torch.Tensor], torch.Tensor],
    model_mode: str = "eval",
) -> PerSampleGradientResult:
    """One forward and one backward per sample; accumulate ``transform(grad)``.

    ``batches`` yields objects with an ``x`` attribute whose first dimension
    indexes samples (a :class:`~remcil.data.batch.SourceBatch` or a
    :class:`~remcil.memory.reservoir.MemoryBatch` both work). For each sample,
    ``scalar_fn(logits, batch, index)`` returns the scalar to differentiate, or
    ``None`` to skip that sample -- which is how an estimator declines a sample
    with no valid labels without distorting the average.

    The accumulator is divided by the number of *contributing* samples, so a
    skipped sample does not silently shrink the estimate.
    """
    if model_mode not in ("eval", "train"):
        raise EstimationError(
            f"model_mode must be 'eval' or 'train', got {model_mode!r}"
        )

    named = [(n, p) for n, p in model.named_parameters()]
    params = [p for _, p in named]
    accumulator = {n: torch.zeros_like(p.detach()) for n, p in named}

    was_training = model.training
    model.eval() if model_mode == "eval" else model.train()

    num_samples = num_forwards = num_grads = num_skipped = num_batches = 0
    try:
        for batch in batches:
            num_batches += 1
            size = int(batch.x.shape[0])
            for index in range(size):
                x = batch.x[index : index + 1]
                logits = model(x)
                num_forwards += 1
                scalar = scalar_fn(logits, batch, index)
                if scalar is None:
                    num_skipped += 1
                    continue
                if scalar.ndim != 0:
                    raise EstimationError(
                        "scalar_fn must return a scalar tensor, got shape "
                        f"{tuple(scalar.shape)}"
                    )
                grads = torch.autograd.grad(
                    scalar, params, retain_graph=False, allow_unused=True
                )
                num_grads += 1
                for (name, _), grad in zip(named, grads, strict=True):
                    if grad is None:
                        continue  # this sample never touched that parameter
                    accumulator[name] += transform(grad.detach())
                num_samples += 1
                if PROGRESS_CALLBACK is not None and num_samples % 100 == 0:
                    PROGRESS_CALLBACK(num_samples)
    finally:
        model.train(was_training)

    if num_samples == 0:
        raise EstimationError(
            "no sample contributed to the importance estimate; every sample was "
            "skipped, which means the estimation stream carries no usable "
            "supervision"
        )

    divisor = float(num_samples)
    for name in accumulator:
        accumulator[name] = accumulator[name] / divisor

    return PerSampleGradientResult(
        values=accumulator,
        num_samples=num_samples,
        num_forwards=num_forwards,
        num_gradient_evaluations=num_grads,
        num_skipped=num_skipped,
        num_batches=num_batches,
    )
