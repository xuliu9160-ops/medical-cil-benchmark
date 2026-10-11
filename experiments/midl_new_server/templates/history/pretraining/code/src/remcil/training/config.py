"""Optimizer and scheduler configuration.

These hold the *shared* optimizer/scheduler hyperparameters every baseline uses.
The run-level configuration (epochs, batch sizes, seeds, output layout) lives in
:class:`remcil.training.runner.RunConfig`, which is the single config object a
formal run is driven by.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class OptimizerConfig:
    """Configuration for the single shared optimizer (AdamW)."""

    name: str = "adamw"
    learning_rate: float = 1e-3
    weight_decay: float = 1e-2
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    def __post_init__(self) -> None:
        if self.name.lower() != "adamw":
            raise ValueError(
                f"unsupported optimizer {self.name!r}; only 'adamw' is supported"
            )
        if not _is_pos_float(self.learning_rate):
            raise ValueError(f"learning_rate must be > 0, got {self.learning_rate!r}")
        if not _is_non_neg_float(self.weight_decay):
            raise ValueError(f"weight_decay must be >= 0, got {self.weight_decay!r}")
        if not _is_pos_float(self.eps):
            raise ValueError(f"eps must be > 0, got {self.eps!r}")
        b1, b2 = self.betas
        if not (0.0 < b1 < 1.0 and 0.0 < b2 < 1.0):
            raise ValueError(f"betas must be in (0, 1), got {self.betas!r}")


@dataclass(frozen=True)
class SchedulerConfig:
    """Linear warmup + cosine decay schedule (shared by all baselines)."""

    total_steps: int
    warmup_steps: int = 0
    min_lr_ratio: float = 0.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.total_steps, bool)
            or not isinstance(self.total_steps, int)
            or self.total_steps <= 0
        ):
            raise ValueError(
                f"total_steps must be a positive int, got {self.total_steps!r}"
            )
        if (
            isinstance(self.warmup_steps, bool)
            or not isinstance(self.warmup_steps, int)
            or self.warmup_steps < 0
        ):
            raise ValueError(
                f"warmup_steps must be a non-negative int, got {self.warmup_steps!r}"
            )
        if self.warmup_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) must be <= total_steps ({self.total_steps})"
            )
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise ValueError(
                f"min_lr_ratio must be in [0, 1], got {self.min_lr_ratio!r}"
            )


def _is_pos_float(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def _is_non_neg_float(value) -> bool:
    return (
        isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0
    )
