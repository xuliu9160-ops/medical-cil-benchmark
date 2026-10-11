"""LwF: learning without forgetting, by distillation from the previous stage.

Objective::

    L = L_current + lambda_old * sum_s w_s * L_KD(s)

``L_current`` is the shared protocol-weighted current-task loss, untouched. The
distillation term is computed **on the current stage's own inputs** -- LwF never
looks at an old image -- by comparing the learner's logits on the previously
seen label prefix against a frozen copy of the previous stage's model.

Multi-label adaptation
----------------------

The original LwF distils a softmax distribution over classes. This benchmark is
multi-label with independent sigmoid outputs, so a single softmax over the old
prefix would assert that exactly one old finding is present. The adaptation is
per-label Bernoulli distillation: each old label is distilled independently,

    L_KD = mean over samples and old labels of
           BCEWithLogits( z_student / T , sigmoid(z_teacher / T) )

This is a necessary adaptation, not a choice between equals, and it is disclosed
as such. The temperature ``T`` and the weight ``lambda_old`` are both explicit
configuration. There is deliberately **no** ``T^2`` factor -- the original paper
does not mandate one, so its absence is disclosed rather than treated as a
defect (see ``docs/DESIGN_DECISIONS.md`` D-F3).

Two things this implementation gets for free
--------------------------------------------

**The teacher is the previous stage's canonical checkpoint, verified.**
``ctx.source_checkpoint_path`` is exactly that file, and the core's
``load_frozen_snapshot`` verifies its protocol, architecture and model-state
hashes before freezing it in ``eval`` mode with ``requires_grad = False``. The
retired implementation pinned the teacher to the first stage; here it is
whichever stage the runner actually came from, so LwF works at every stage of an
arbitrarily long protocol.

**No second student forward.** The shared engine already produced the learner's
logits for this step's inputs and exposes them on ``CurrentTaskLoss``, so the
distillation reads ``current.source_logits(source)[:, :n_old]``. Teacher and
student are therefore guaranteed to have seen the *identical* tensor, and LwF
adds no forward on the learner at all -- only the frozen teacher's.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Union

import torch
import torch.nn.functional as F

from remcil.training.method import MethodAdapter
from remcil.training.snapshot import FrozenSnapshot, load_frozen_snapshot

METHOD_NAME = "lwf"
CONFIG_SCHEMA_VERSION = 1

_CONFIG_KEYS = frozenset({"schema_version", "method", "method_hyperparameters"})
_HYPERPARAMETERS = frozenset({"lambda_old", "temperature"})


class LwFConfigError(ValueError):
    """Raised when an LwF config file is malformed."""


class LwFStateError(RuntimeError):
    """Raised when LwF's teacher state violates its contract."""


def bernoulli_distillation(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float,
) -> torch.Tensor:
    """Per-label Bernoulli distillation over the old-class prefix.

    ``BCEWithLogits(z_s / T, sigmoid(z_t / T))``, meaned over samples and
    labels. The teacher's soft targets are detached: distillation must not
    backpropagate into the teacher (which is frozen anyway, so this is a second
    line of defence rather than the only one).

    No ``T^2`` rescaling is applied. With ``T = 1`` this is exactly a
    soft-target BCE.
    """
    if student_logits.shape != teacher_logits.shape:
        raise LwFStateError(
            "distillation shape mismatch: student "
            f"{tuple(student_logits.shape)} vs teacher "
            f"{tuple(teacher_logits.shape)}"
        )
    if temperature <= 0:
        raise LwFConfigError(f"temperature must be > 0, got {temperature!r}")
    soft_targets = torch.sigmoid(teacher_logits.detach() / temperature)
    return F.binary_cross_entropy_with_logits(
        student_logits / temperature, soft_targets
    )


@dataclass(frozen=True)
class LwFConfig:
    """LwF's hyperparameters.

    ``lambda_old = 0`` disables distillation entirely: no teacher is even
    loaded, so LwF is exactly the control condition.
    """

    lambda_old: float = 1.0
    temperature: float = 2.0
    method: str = METHOD_NAME
    schema_version: int = CONFIG_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if isinstance(self.lambda_old, bool) or not isinstance(
            self.lambda_old, (int, float)
        ):
            raise LwFConfigError("lambda_old must be a number")
        if self.lambda_old < 0:
            raise LwFConfigError(f"lambda_old must be >= 0, got {self.lambda_old!r}")
        if isinstance(self.temperature, bool) or not isinstance(
            self.temperature, (int, float)
        ):
            raise LwFConfigError("temperature must be a number")
        if self.temperature <= 0:
            raise LwFConfigError(f"temperature must be > 0, got {self.temperature!r}")

    @property
    def is_degenerate(self) -> bool:
        return self.lambda_old == 0.0

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "LwFConfig":
        if not isinstance(data, Mapping):
            raise LwFConfigError("config must be a JSON object")
        extra = set(data) - _CONFIG_KEYS
        if extra:
            raise LwFConfigError(f"unknown config field(s): {sorted(extra)}")
        for required in sorted(_CONFIG_KEYS):
            if required not in data:
                raise LwFConfigError(f"config is missing {required!r}")
        if data["schema_version"] != CONFIG_SCHEMA_VERSION:
            raise LwFConfigError(
                f"unsupported schema_version {data['schema_version']!r}; "
                f"supported: {CONFIG_SCHEMA_VERSION}"
            )
        if data["method"] != METHOD_NAME:
            raise LwFConfigError(
                f"expected method {METHOD_NAME!r}, got {data['method']!r}"
            )
        hyper = data["method_hyperparameters"]
        if not isinstance(hyper, Mapping):
            raise LwFConfigError("'method_hyperparameters' must be a JSON object")
        unknown = set(hyper) - _HYPERPARAMETERS
        if unknown:
            raise LwFConfigError(f"unknown hyperparameter(s): {sorted(unknown)}")
        for required in sorted(_HYPERPARAMETERS):
            if required not in hyper:
                raise LwFConfigError(f"hyperparameters are missing {required!r}")
        return cls(**hyper)

    @classmethod
    def from_json(cls, path: Union[str, Path]) -> "LwFConfig":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def hyperparameters(self) -> Dict[str, Any]:
        return {
            "lambda_old": float(self.lambda_old),
            "temperature": float(self.temperature),
        }


class LwF(MethodAdapter):
    """Distillation from a frozen copy of the previous stage's model."""

    name = METHOD_NAME

    def __init__(self, config: LwFConfig):
        if not isinstance(config, LwFConfig):
            raise LwFConfigError(
                f"config must be an LwFConfig, got {type(config).__name__}"
            )
        self.config = config
        self.teacher: Optional[FrozenSnapshot] = None
        self._spec = None
        self._stage: Optional[str] = None
        self._teacher_fingerprint: Optional[str] = None
        self.stats: Dict[str, Any] = {
            "kd_steps": 0,
            "steps_without_kd": 0,
            "teacher_forwards": 0,
            "old_class_count": 0,
            "teacher_stage": None,
        }

    # -- lifecycle --------------------------------------------------------
    def on_stage_start(self, ctx) -> None:
        """Load the previous stage's checkpoint as a frozen teacher.

        Nothing is loaded at the first stage (there is no previous stage) or
        when ``lambda_old == 0`` (there is nothing to distil), so in both cases
        LwF is exactly the control condition rather than the control condition
        plus a wasted file read.
        """
        self._spec = ctx.spec
        self._stage = ctx.stage
        self.teacher = None
        self._teacher_fingerprint = None
        self.stats["teacher_stage"] = None
        self.stats["old_class_count"] = 0

        if self.config.lambda_old == 0.0 or ctx.is_first_stage:
            return
        if ctx.source_checkpoint_path is None:
            raise LwFStateError(
                f"stage {ctx.stage!r} is not the first stage but the runner "
                "supplied no source checkpoint, so no teacher can be loaded"
            )

        previous = ctx.spec.stage_names[ctx.stage_index - 1]
        teacher = load_frozen_snapshot(
            ctx.source_checkpoint_path,
            ctx.spec,
            expected_stage=previous,
            device=ctx.device,
        )
        expected = getattr(ctx, "source_model_state_sha256", None)
        if expected is not None and teacher.model_state_sha256 != expected:
            raise LwFStateError(
                "the loaded teacher is not the checkpoint the runner started "
                f"this stage from: {teacher.model_state_sha256} != {expected}"
            )
        self.teacher = teacher
        self._teacher_fingerprint = teacher.model_state_sha256
        self.stats["teacher_stage"] = teacher.stage
        self.stats["old_class_count"] = teacher.head_num_classes

    def on_stage_end(self, ctx) -> None:
        """Prove the teacher never changed during the stage."""
        if self.teacher is not None:
            self.teacher.verify_frozen()
            current = self.teacher.verify_unchanged()
            if current != self._teacher_fingerprint:  # pragma: no cover
                raise LwFStateError("the teacher changed during the stage")

    # -- the distillation term --------------------------------------------
    def extra_loss(self, model, current) -> Optional[torch.Tensor]:
        if self.teacher is None:
            self.stats["steps_without_kd"] += 1
            return None
        if self._spec is None:
            raise LwFStateError(
                "LwF.extra_loss was called before on_stage_start; the runner "
                "always calls it first"
            )

        n_old = self.teacher.head_num_classes
        weights = self._spec.source_sampling
        total: Optional[torch.Tensor] = None

        for source, batch in current.batch:
            # the learner already forwarded this exact tensor; reuse it, so
            # teacher and student are guaranteed to see identical input and the
            # learner is forwarded no extra times
            student = current.source_logits(source)
            if int(student.shape[1]) < n_old:
                raise LwFStateError(
                    f"the learner's head is {int(student.shape[1])} wide but the "
                    f"teacher covers {n_old} previously seen classes"
                )
            teacher_logits = self.teacher.logits(batch.x)
            if int(teacher_logits.shape[1]) != n_old:
                raise LwFStateError(
                    f"teacher produced {int(teacher_logits.shape[1])} logits, "
                    f"expected {n_old}"
                )
            self.stats["teacher_forwards"] += 1

            indices = list(range(n_old))
            if self._spec.supervision_policy == "source_first_open":
                from remcil.compensation.visibility import visible_indices
                indices = list(visible_indices(self._spec, self._stage, source, before=True))
            if not indices:
                continue
            term = bernoulli_distillation(
                student[:, indices], teacher_logits[:, indices], self.config.temperature
            )
            weighted = weights.weight(source) * term
            total = weighted if total is None else total + weighted

        if total is None:  # pragma: no cover - a step always has sources
            self.stats["steps_without_kd"] += 1
            return None
        self.stats["kd_steps"] += 1
        return self.config.lambda_old * total

    # -- resume -----------------------------------------------------------
    def state_dict(self) -> Optional[Dict[str, Any]]:
        """LwF keeps no learned state; only accounting worth carrying over.

        The teacher is not serialized: it *is* the previous stage's canonical
        checkpoint, so a resumed run reloads it from that file and verifies its
        hashes again, which is strictly better than trusting a copy.
        """
        return {"stats": dict(self.stats)}

    def load_state_dict(self, state: Optional[Dict[str, Any]]) -> None:
        if not state:
            return
        self.stats.update(state.get("stats", {}))

    # -- provenance -------------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        described = super().describe()
        described["uses_teacher"] = self.config.lambda_old > 0
        described["hyperparameters"] = self.config.hyperparameters()
        described["objective"] = "L_current + lambda_old * sum_s w_s * L_KD(s)"
        described["teacher"] = (
            "the previous stage's canonical checkpoint, loaded from its file "
            "and verified (protocol, architecture and model-state hashes), "
            "frozen in eval mode with requires_grad = False"
        )
        described["distillation"] = (
            "per-label Bernoulli KD over the previously seen label prefix, on "
            "the current stage's own inputs; no T^2 factor"
        )
        # ``uses_current_data_only`` stays True: distillation runs on this
        # stage's own inputs, so LwF reads no stored or historical image.
        described["extra_learner_forwards_per_step"] = 0
        described["stats"] = dict(self.stats)
        return described
