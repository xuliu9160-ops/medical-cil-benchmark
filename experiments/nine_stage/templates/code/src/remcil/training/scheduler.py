"""Shared linear-warmup + cosine-decay learning-rate scheduler.

The schedule depends only on ``(base_lr, total_steps, warmup_steps,
min_lr_ratio)``. It is stepped **once per optimizer update** (not per epoch) and
applies the same multiplicative factor to every parameter group, so body and
head groups always share the same learning rate (only their ``weight_decay``
differs). All baselines share this scheduler.
"""

from __future__ import annotations

import math

from remcil.training.config import SchedulerConfig


def lr_multiplier(
    step: int, total_steps: int, warmup_steps: int, min_lr_ratio: float
) -> float:
    """Learning-rate multiplier for a 0-indexed update step.

    * ``step < warmup_steps``: linear warmup from ``1/warmup_steps`` to ``1.0``.
    * otherwise: cosine decay from ``1.0`` down to ``min_lr_ratio``, reaching
      ``min_lr_ratio`` exactly at the final step (``step == total_steps - 1``).
    * ``step >= total_steps``: clamped to ``min_lr_ratio``.
    """
    if step < 0:
        raise ValueError(f"step must be >= 0, got {step}")
    if warmup_steps > 0 and step < warmup_steps:
        return (step + 1) / warmup_steps
    if step >= total_steps:
        return min_lr_ratio
    decay_steps = total_steps - warmup_steps
    if decay_steps <= 1:
        return min_lr_ratio
    progress = (step - warmup_steps) / (decay_steps - 1)
    progress = min(max(progress, 0.0), 1.0)
    return min_lr_ratio + (1.0 - min_lr_ratio) * 0.5 * (
        1.0 + math.cos(math.pi * progress)
    )


class WarmupCosineScheduler:
    """Linear warmup + cosine decay, stepped once per optimizer update.

    Construction sets the optimizer to the step-0 learning rate; each ``step()``
    advances to the next update. The learning rate for the t-th optimizer update
    is ``base_lr * lr_multiplier(t, ...)``.
    """

    def __init__(self, optimizer, scheduler_config: SchedulerConfig):
        self.optimizer = optimizer
        self.total_steps = scheduler_config.total_steps
        self.warmup_steps = scheduler_config.warmup_steps
        self.min_lr_ratio = scheduler_config.min_lr_ratio
        # Capture the base (pre-schedule) learning rate of each group. torch >=2.2
        # no longer stores ``initial_lr`` in ``param_groups``, so we snapshot it
        # here before mutating anything.
        self._base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self._step = 0
        self._apply(0)

    def _multiplier(self, step: int) -> float:
        return lr_multiplier(
            step, self.total_steps, self.warmup_steps, self.min_lr_ratio
        )

    def _apply(self, step: int) -> None:
        mult = self._multiplier(step)
        for base_lr, group in zip(
            self._base_lrs, self.optimizer.param_groups, strict=True
        ):
            group["lr"] = base_lr * mult

    @property
    def current_step(self) -> int:
        return self._step

    def get_last_lr(self):
        return [float(group["lr"]) for group in self.optimizer.param_groups]

    def step(self) -> None:
        self._step += 1
        self._apply(self._step)

    # -- serialization ----------------------------------------------------
    def state_dict(self) -> dict:
        """Everything needed to resume the schedule bit-exactly.

        ``base_lrs`` is included because it is captured from the optimizer at
        construction time; a resumed run must not silently re-derive it from a
        different config.
        """
        return {
            "step": self._step,
            "total_steps": self.total_steps,
            "warmup_steps": self.warmup_steps,
            "min_lr_ratio": self.min_lr_ratio,
            "base_lrs": list(self._base_lrs),
        }

    def load_state_dict(self, state: dict) -> None:
        """Restore a schedule saved by :meth:`state_dict` and re-apply the lr.

        The schedule shape must match: resuming a 1000-step cosine schedule into
        a 500-step one would silently change every future learning rate, so it
        is rejected instead.
        """
        for key in ("step", "total_steps", "warmup_steps", "min_lr_ratio", "base_lrs"):
            if key not in state:
                raise ValueError(f"scheduler state is missing {key!r}")
        for key, current in (
            ("total_steps", self.total_steps),
            ("warmup_steps", self.warmup_steps),
            ("min_lr_ratio", self.min_lr_ratio),
        ):
            if state[key] != current:
                raise ValueError(
                    f"scheduler state {key}={state[key]!r} does not match the "
                    f"reconstructed schedule ({current!r}); the learning-rate "
                    "trajectory would change"
                )
        if len(state["base_lrs"]) != len(self._base_lrs):
            raise ValueError(
                f"scheduler state has {len(state['base_lrs'])} parameter groups "
                f"but the optimizer has {len(self._base_lrs)}"
            )
        self._base_lrs = [float(v) for v in state["base_lrs"]]
        self._step = int(state["step"])
        self._apply(self._step)


def build_scheduler(
    optimizer, scheduler_config: SchedulerConfig
) -> WarmupCosineScheduler:
    return WarmupCosineScheduler(optimizer, scheduler_config)
