"""EWC: elastic weight consolidation, multi-anchor, empirical diagonal Fisher.

Objective::

    L = L_current + (lambda_ewc / 2) * sum_{s < t} sum_i F_i^(s) * (theta_i - theta*_i^(s))^2

One ``(anchor, importance)`` pair is kept per completed stage and every pair
penalizes independently -- the **multi-anchor** form. The two-task special case
that a single anchor represents is not enough here: with three stages, a single
running anchor would let the parameters drift away from stage 1's solution as
long as they stayed near stage 2's, which is exactly the forgetting the method
is supposed to prevent.

The estimator
-------------

``F^(s)`` is the **empirical diagonal Fisher**: the mean over stage *s*'s own
training samples of the squared per-sample gradient, taken at that stage's final
parameters. It is empirical (the gradient of the *observed* labels' loss, not an
expectation over the model's predictive distribution) and diagonal, and the
main-table name says so -- "EWC (empirical diagonal Fisher)" -- because the
distinction changes the numbers.

The scalar differentiated per sample is exactly the masked BCE used in training.
That makes ``F`` the empirical Fisher of *the objective actually being
minimized*, normalized the same way, rather than of an unnormalized
log-likelihood the run never optimizes. A sample with no valid labels at this
stage is skipped rather than counted as zero.

The two easy mistakes here -- squaring a batch mean instead of meaning the
squares, and letting a parameter a sample never touched pick up importance --
are both handled once, in the shared
``remcil.regularization.estimate.accumulate_per_sample_gradients``.

Dimension balance
-----------------

``F^(s) = sum_source w_source * F^(s)_source`` using the protocol's own loss
weights. This is not merely consistent with the training objective: EWC's Fisher
approximates the curvature of the loss being minimized, and that loss *is* the
weighted sum, so the weighted Fisher is the correct one. A sample-count-weighted
pool would make the larger source's parameters look more important than the
protocol says they are.

Cost
----

Estimation runs once at the end of each stage, over
``ctx.train_source_loaders()`` -- a fresh, unshuffled, complete pass over that
stage's own data (D-D9) -- with one forward and one gradient per sample. EWC
stores no images: the pass happens once, at ``theta*``, and nothing from it is
kept but the diagonal.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from remcil.data.batch import prefix_slice_labels
from remcil.losses.masked_bce import masked_bce_with_logits
from remcil.regularization.estimate import (
    accumulate_per_sample_gradients,
    square_transform,
)
from remcil.regularization.importance import (
    ConsolidationEntry,
    ConsolidationState,
    ParameterImportance,
    build_anchor,
    quadratic_penalty,
)
from remcil.training.checkpoint import model_state_sha256
from remcil.training.device import to_model
from remcil.training.method import MethodAdapter

METHOD_NAME = "ewc"
CONFIG_SCHEMA_VERSION = 1
ESTIMATOR = "empirical_diagonal_fisher"

_CONFIG_KEYS = frozenset({"schema_version", "method", "method_hyperparameters"})
_HYPERPARAMETERS = frozenset({"lambda_ewc"})


class EWCConfigError(ValueError):
    """Raised when an EWC config file is malformed."""


class EWCStateError(RuntimeError):
    """Raised when EWC's consolidation state violates its contract."""


@dataclass(frozen=True)
class EWCConfig:
    """EWC's hyperparameters.

    ``lambda_ewc = 0`` disables the method entirely: no penalty is added and no
    Fisher is estimated, so EWC is exactly the control condition.
    """

    lambda_ewc: float = 1.0
    method: str = METHOD_NAME
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.lambda_ewc, bool) or not isinstance(
            self.lambda_ewc, (int, float)
        ):
            raise EWCConfigError("lambda_ewc must be a number")
        if self.lambda_ewc < 0:
            raise EWCConfigError(f"lambda_ewc must be >= 0, got {self.lambda_ewc!r}")

    @property
    def is_degenerate(self) -> bool:
        return self.lambda_ewc == 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EWCConfig":
        if not isinstance(data, Mapping):
            raise EWCConfigError("config must be a JSON object")
        extra = set(data) - _CONFIG_KEYS
        if extra:
            raise EWCConfigError(f"unknown config field(s): {sorted(extra)}")
        for required in sorted(_CONFIG_KEYS):
            if required not in data:
                raise EWCConfigError(f"config is missing {required!r}")
        if data["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise EWCConfigError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"supported: {CONFIG_SCHEMA_VERSION}"
            )
        if data["method"] != METHOD_NAME:
            raise EWCConfigError(
                f"expected method {METHOD_NAME!r}, got {data['method']!r}"
            )
        hyper = data["method_hyperparameters"]
        if not isinstance(hyper, Mapping):
            raise EWCConfigError("'method_hyperparameters' must be a JSON object")
        unknown = set(hyper) - _HYPERPARAMETERS
        if unknown:
            raise EWCConfigError(f"unknown hyperparameter(s): {sorted(unknown)}")
        for required in sorted(_HYPERPARAMETERS):
            if required not in hyper:
                raise EWCConfigError(f"hyperparameters are missing {required!r}")
        return cls(**hyper)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "EWCConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def hyperparameters(self) -> Dict[str, Any]:
        return {"lambda_ewc": float(self.lambda_ewc)}


def fisher_scalar_fn(head_size: int):
    """The per-sample scalar whose gradient is squared into the Fisher.

    Exactly the masked BCE used in training, restricted to this stage's head
    width. Returns ``None`` for a sample with no valid label at this stage, so
    the estimator skips it instead of averaging in a zero.
    """

    def scalar_fn(logits, batch, index):
        target, mask = prefix_slice_labels(
            batch.target[index : index + 1],
            batch.valid_label_mask[index : index + 1],
            head_size,
        )
        if not bool(mask.any()):
            return None
        return masked_bce_with_logits(logits, target, mask)

    return scalar_fn


class EWC(MethodAdapter):
    """Multi-anchor EWC with an empirical diagonal Fisher."""

    name = METHOD_NAME

    def __init__(self, config: EWCConfig):
        if not isinstance(config, EWCConfig):
            raise EWCConfigError(
                f"config must be an EWCConfig, got {type(config).__name__}"
            )
        self.config = config
        self.state = ConsolidationState()
        self._state_version = 0
        self._active_entries: tuple = ()
        self._spec = None
        self.stats: Dict[str, Any] = {
            "penalty_steps": 0,
            "steps_without_penalty": 0,
            "fisher_samples": {},
            "fisher_forwards": {},
            "fisher_skipped": {},
        }

    # -- lifecycle --------------------------------------------------------
    def on_stage_start(self, ctx) -> None:
        """Move every stored entry to the compute device, once per stage.

        The consolidation state is canonically on the CPU (D-D6), because at
        88.8 M parameters two tensors per completed stage is 1.4 GB by the third
        stage. Moving it once per stage costs about 0.1 s; moving it per step
        would cost that on every step.
        """
        self._spec = ctx.spec
        if self.config.is_degenerate or len(self.state) == 0:
            self._active_entries = ()
            return
        self._active_entries = tuple(entry.to(ctx.device) for entry in self.state)

    def on_stage_end(self, ctx) -> None:
        """Estimate this stage's Fisher at ``theta*`` and anchor there.

        The runner calls this before the canonical checkpoint is written, so the
        parameters seen here are exactly the weights that checkpoint will hold.
        """
        if self.config.is_degenerate:
            return
        importance = self._estimate_fisher(ctx)
        anchor = build_anchor(
            ctx.model,
            ctx.stage,
            model_state_sha256=model_state_sha256(ctx.model.state_dict()),
        )
        self.state = self.state.add(
            ConsolidationEntry(anchor=anchor, importance=importance)
        )
        self._state_version += 1
        self._active_entries = ()

    def _estimate_fisher(self, ctx) -> ParameterImportance:
        head_size = ctx.spec.cumulative_head_size(ctx.stage)
        scalar_fn = fisher_scalar_fn(head_size)
        weights = ctx.spec.source_sampling

        total: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(param.detach(), device="cpu")
            for name, param in ctx.model.named_parameters()
        }
        samples: Dict[str, int] = {}
        forwards: Dict[str, int] = {}
        skipped: Dict[str, int] = {}

        loaders = ctx.train_source_loaders()
        for source in ctx.spec.source_names:
            result = accumulate_per_sample_gradients(
                ctx.model,
                (to_model(ctx.model, batch) for batch in loaders[source]),
                scalar_fn=scalar_fn,
                transform=square_transform,
            )
            weight = weights.weight(source)
            for name, value in result.values.items():
                total[name] += weight * value.detach().to(device="cpu")
            samples[source] = result.num_samples
            forwards[source] = result.num_forwards
            skipped[source] = result.num_skipped

        self.stats["fisher_samples"][ctx.stage] = samples
        self.stats["fisher_forwards"][ctx.stage] = forwards
        self.stats["fisher_skipped"][ctx.stage] = skipped

        return ParameterImportance(
            stage=ctx.stage,
            values=total,
            estimator=ESTIMATOR,
            num_samples=sum(samples.values()),
        )

    # -- the penalty ------------------------------------------------------
    def extra_loss(self, model, current) -> Optional[torch.Tensor]:
        if not self._active_entries:
            self.stats["steps_without_penalty"] += 1
            return None
        penalty = quadratic_penalty(model, self._active_entries, half=True)
        if penalty is None:  # pragma: no cover - guarded by the check above
            self.stats["steps_without_penalty"] += 1
            return None
        self.stats["penalty_steps"] += 1
        return self.config.lambda_ewc * penalty

    # -- resume -----------------------------------------------------------
    def state_version(self) -> int:
        """The consolidation state changes once per stage, in ``on_stage_end``.

        The resume checkpoint is written every epoch, and at the frozen
        architecture this state is 1.42 GB by the third stage, so embedding it
        would rewrite gigabytes every epoch for nothing -- and the ``torch.save``
        spike that causes is what killed the first real-architecture smoke run.
        Reporting a version lets the runner write the state to its own file only
        when it actually changes (D-D10).
        """
        return self._state_version

    def checkpoint_state_dict(self):
        return {"consolidation": self.state.state_dict()}

    def checkpoint_runtime_state_dict(self):
        return {"stats": dict(self.stats)}

    def state_dict(self) -> Optional[Dict[str, Any]]:
        return {
            "consolidation": self.state.state_dict(),
            "stats": dict(self.stats),
        }

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        consolidation = state.get("consolidation")
        if consolidation is not None:
            restored = ConsolidationState()
            restored.load_state_dict(consolidation)
            for entry in restored:
                if entry.importance.estimator != ESTIMATOR:
                    raise EWCStateError(
                        f"stage {entry.stage!r} carries importance estimated by "
                        f"{entry.importance.estimator!r}, not {ESTIMATOR!r}"
                    )
            self.state = restored
            self._state_version = len(restored)
        self.stats.update(state.get("stats", {}))

    # -- provenance -------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        described = super().describe()
        described["uses_parameter_importance"] = not self.config.is_degenerate
        described["hyperparameters"] = self.config.hyperparameters()
        described["objective"] = (
            "L_current + (lambda_ewc / 2) * sum_{s<t} sum_i F_i^(s) "
            "(theta_i - theta*_i^(s))^2"
        )
        described["estimator"] = ESTIMATOR
        described["anchors"] = "one per completed stage (multi-anchor)"
        described["fisher_scalar"] = (
            "the per-sample masked BCE used in training, so F is the empirical "
            "Fisher of the objective actually minimized"
        )
        described["fisher_source_combination"] = (
            "sum_source w_source * F_source, using the protocol's loss weights"
        )
        described["consolidation"] = self.state.describe()
        described["stats"] = dict(self.stats)
        return described
