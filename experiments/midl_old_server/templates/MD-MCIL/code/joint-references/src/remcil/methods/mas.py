"""MAS: memory aware synapses, accumulated Omega against the most recent anchor.

Objective::

    L = L_current + lambda_mas * sum_i Omega_i * (theta_i - theta*_i)^2

**No** ``1/2``. The author's code multiplies the difference by
``2 * reg_lambda * omega`` (``MAS_based_Training.py:80``), which is the gradient
of exactly the expression above -- so inserting a half would silently halve the
regularization relative to every published MAS number.

**One accumulated Omega, one anchor.** ``Omega`` accumulates across stages
(``acc_omega = prev_omega + new_omega``, ``MAS_based_Training.py:625-638``) and
the anchor is re-taken at every stage boundary
(``init_val = param.data.clone()``, ``MAS_based_Training.py:610``) -- so the
anchor is the **most recent** checkpoint, not the first. This is the structural
difference from EWC, which keeps one ``(anchor, importance)`` pair per completed
stage and penalizes against all of them at once.

The estimator
-------------

``Omega`` is the mean over the stage's samples of the absolute per-sample
gradient of the squared L2 norm of the model's outputs:

    Omega_i += | d/d theta_i  ||f(x)||_2^2 |

Two consequences that matter for this benchmark:

* **It uses no labels.** MAS measures how much a parameter changes the model's
  *function*, not how much it changes a loss. So it is untouched by the
  supervision masks, and a sample with no valid label at this stage still
  contributes -- which is the opposite of EWC's rule, and correct for both.
* **It is per sample, by the author's own default.** The accumulating entry
  point ``MAS_Omega_Acuumelation`` defaults to ``b1=True``, i.e.
  ``update_batch_size = 1`` (``MAS.py:147,172``), described in its own docstring
  as mimicking the online setting. The non-accumulating variants default to
  per-batch, which is why this had to be read rather than assumed.

Because it is unqualified in all of these respects, MAS may be reported as plain
**MAS** (D-F2).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch

from remcil.regularization.estimate import (
    abs_transform,
    accumulate_per_sample_gradients,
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

METHOD_NAME = "mas"
CONFIG_SCHEMA_VERSION = 1
ESTIMATOR = "mas_omega"

_CONFIG_KEYS = frozenset({"schema_version", "method", "method_hyperparameters"})
_HYPERPARAMETERS = frozenset({"lambda_mas"})


class MASConfigError(ValueError):
    """Raised when a MAS config file is malformed."""


class MASStateError(RuntimeError):
    """Raised when MAS's consolidation state violates its contract."""


@dataclass(frozen=True)
class MASConfig:
    """MAS's hyperparameters.

    ``lambda_mas = 0`` disables the method entirely: no penalty is added and no
    Omega is estimated, so MAS is exactly the control condition.
    """

    lambda_mas: float = 1.0
    method: str = METHOD_NAME
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.lambda_mas, bool) or not isinstance(
            self.lambda_mas, (int, float)
        ):
            raise MASConfigError("lambda_mas must be a number")
        if self.lambda_mas < 0:
            raise MASConfigError(f"lambda_mas must be >= 0, got {self.lambda_mas!r}")

    @property
    def is_degenerate(self) -> bool:
        return self.lambda_mas == 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "MASConfig":
        if not isinstance(data, Mapping):
            raise MASConfigError("config must be a JSON object")
        extra = set(data) - _CONFIG_KEYS
        if extra:
            raise MASConfigError(f"unknown config field(s): {sorted(extra)}")
        for required in sorted(_CONFIG_KEYS):
            if required not in data:
                raise MASConfigError(f"config is missing {required!r}")
        if data["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise MASConfigError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"supported: {CONFIG_SCHEMA_VERSION}"
            )
        if data["method"] != METHOD_NAME:
            raise MASConfigError(
                f"expected method {METHOD_NAME!r}, got {data['method']!r}"
            )
        hyper = data["method_hyperparameters"]
        if not isinstance(hyper, Mapping):
            raise MASConfigError("'method_hyperparameters' must be a JSON object")
        unknown = set(hyper) - _HYPERPARAMETERS
        if unknown:
            raise MASConfigError(f"unknown hyperparameter(s): {sorted(unknown)}")
        for required in sorted(_HYPERPARAMETERS):
            if required not in hyper:
                raise MASConfigError(f"hyperparameters are missing {required!r}")
        return cls(**hyper)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "MASConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def hyperparameters(self) -> Dict[str, Any]:
        return {"lambda_mas": float(self.lambda_mas)}


def squared_output_norm(logits, batch, index):  # noqa: ARG001 - estimator signature
    """``||f(x)||_2^2`` -- the scalar MAS differentiates.

    ``batch`` and ``index`` are accepted and deliberately unused: MAS measures
    sensitivity of the model's *function*, not of a loss, so it reads no label
    and no supervision mask. That is why a sample with no valid label at this
    stage still contributes to Omega, unlike EWC's Fisher.
    """
    return logits.pow(2).sum()


class MAS(MethodAdapter):
    """Accumulated Omega against the most recent anchor, with no ``1/2``."""

    name = METHOD_NAME

    def __init__(self, config: MASConfig):
        if not isinstance(config, MASConfig):
            raise MASConfigError(
                f"config must be a MASConfig, got {type(config).__name__}"
            )
        self.config = config
        self.state = ConsolidationState()
        self._state_version = 0
        self._active_entry: Optional[ConsolidationEntry] = None
        self.stats: Dict[str, Any] = {
            "penalty_steps": 0,
            "steps_without_penalty": 0,
            "omega_samples": {},
            "omega_forwards": {},
        }

    # -- lifecycle --------------------------------------------------------
    def on_stage_start(self, ctx) -> None:
        """Collapse every stored stage into the one entry MAS penalizes with.

        ``accumulated_entry`` sums every Omega and pairs the total with the most
        recent anchor -- the author's form. Narrower maps are zero-padded rather
        than truncated (D-F6), so the head rows introduced by the *previous*
        stage keep the importance that stage estimated for them.

        The result is moved to the compute device once per stage, never per step
        (D-D6).
        """
        if self.config.is_degenerate or len(self.state) == 0:
            self._active_entry = None
            return
        self._active_entry = self.state.accumulated_entry(ctx.stage).to(ctx.device)

    def on_stage_end(self, ctx) -> None:
        """Estimate this stage's Omega at ``theta*`` and re-anchor there."""
        if self.config.is_degenerate:
            return
        importance = self._estimate_omega(ctx)
        anchor = build_anchor(
            ctx.model,
            ctx.stage,
            model_state_sha256=model_state_sha256(ctx.model.state_dict()),
        )
        self.state = self.state.add(
            ConsolidationEntry(anchor=anchor, importance=importance)
        )
        self._state_version += 1
        self._active_entry = None

    def _estimate_omega(self, ctx) -> ParameterImportance:
        weights = ctx.spec.source_sampling
        total: Dict[str, torch.Tensor] = {
            name: torch.zeros_like(param.detach(), device="cpu")
            for name, param in ctx.model.named_parameters()
        }
        samples: Dict[str, int] = {}
        forwards: Dict[str, int] = {}

        loaders = ctx.train_source_loaders()
        for source in ctx.spec.source_names:
            result = accumulate_per_sample_gradients(
                ctx.model,
                (to_model(ctx.model, batch) for batch in loaders[source]),
                scalar_fn=squared_output_norm,
                transform=abs_transform,
            )
            weight = weights.weight(source)
            for name, value in result.values.items():
                total[name] += weight * value.detach().to(device="cpu")
            samples[source] = result.num_samples
            forwards[source] = result.num_forwards

        self.stats["omega_samples"][ctx.stage] = samples
        self.stats["omega_forwards"][ctx.stage] = forwards

        return ParameterImportance(
            stage=ctx.stage,
            values=total,
            estimator=ESTIMATOR,
            num_samples=sum(samples.values()),
        )

    # -- the penalty ------------------------------------------------------
    def extra_loss(self, model, current) -> Optional[torch.Tensor]:
        if self._active_entry is None:
            self.stats["steps_without_penalty"] += 1
            return None
        penalty = quadratic_penalty(model, [self._active_entry], half=False)
        if penalty is None:  # pragma: no cover - guarded by the check above
            self.stats["steps_without_penalty"] += 1
            return None
        self.stats["penalty_steps"] += 1
        return self.config.lambda_mas * penalty

    # -- resume -----------------------------------------------------------
    def state_version(self) -> int:
        """The accumulated Omega and its anchor change once per stage.

        Both are replaced in ``on_stage_end`` and nowhere else, while the resume
        checkpoint is written every epoch. At the frozen architecture this state
        is 1.42 GB by the third stage, so embedding it would rewrite gigabytes
        every epoch for nothing -- and the ``torch.save`` spike that causes is
        what killed the first real-architecture smoke run. Reporting a version
        lets the runner write the state to its own file only when it actually
        changes (D-D10).
        """
        return self._state_version

    def checkpoint_state_dict(self):
        return {"consolidation": self.state.state_dict()}

    def checkpoint_runtime_state_dict(self):
        return {"stats": dict(self.stats)}

    def state_dict(self) -> Optional[Dict[str, Any]]:
        return {"consolidation": self.state.state_dict(), "stats": dict(self.stats)}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        consolidation = state.get("consolidation")
        if consolidation is not None:
            restored = ConsolidationState()
            restored.load_state_dict(consolidation)
            for entry in restored:
                if entry.importance.estimator != ESTIMATOR:
                    raise MASStateError(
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
            "L_current + lambda_mas * sum_i Omega_i (theta_i - theta*_i)^2 (no 1/2)"
        )
        described["estimator"] = ESTIMATOR
        described["anchors"] = (
            "one accumulated Omega against the most recent anchor (the author's form)"
        )
        described["omega_scalar"] = (
            "the squared L2 norm of the model's outputs; MAS reads no label and "
            "no supervision mask"
        )
        described["omega_source_combination"] = (
            "sum_source w_source * Omega_source, using the protocol's loss weights"
        )
        described["consolidation"] = self.state.describe()
        described["stats"] = dict(self.stats)
        return described
