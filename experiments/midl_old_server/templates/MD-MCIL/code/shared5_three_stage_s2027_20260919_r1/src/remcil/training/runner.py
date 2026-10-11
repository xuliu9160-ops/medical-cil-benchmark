"""The formal run: config -> train -> evaluate -> checkpoint, with resume.

The runner owns the continual loop so that no method can accidentally change it:

for each stage in protocol order
    load the previous stage's canonical checkpoint (verified, from a path)
    expand the cumulative head to this stage's width
    build a FRESH optimizer and a FRESH scheduler (total_steps = epochs * steps)
    method.on_stage_start
    for each epoch
        rebuild the loaders with epoch_order_seed(base, epoch)
        one pass: per-source forward -> weighted loss -> one backward -> one step
        write a resume checkpoint
        method.on_epoch_end
    method.on_stage_end
    write this stage's canonical checkpoint
    evaluate on the fixed test cohorts, per source, dimension-balanced
    append to the forgetting history and write the stage report

Everything a later audit needs is written to disk: a run manifest carrying the
protocol hash, the config hash and the architecture hash, and per stage the
canonical checkpoint's ``model_state_sha256`` -- the fairness anchor that must
be identical across methods.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

import torch

from remcil.data.synthetic import (
    build_mixed_stage_loader,
    build_source_loader,
    epoch_order_seed,
)
from remcil.evaluation.aggregate import ClassAP
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.stage_report import StageEvaluation, evaluate_stage
from remcil.models.config import ModelConfig, model_config_to_dict
from remcil.models.factory import build_initial_model
from remcil.protocol import (
    ProtocolSpec,
    canonical_json_bytes,
    sha256_hex,
)
from remcil.training.checkpoint import (
    RESUME_KIND,
    architecture_sha256,
    load_checkpoint,
    load_for_stage,
    model_state_sha256,
    save_canonical_checkpoint,
    save_method_state,
    save_resume_checkpoint,
)
from remcil.training.config import OptimizerConfig, SchedulerConfig
from remcil.training.data_provider import StageDataProvider, check_sources
from remcil.training.engine import EpochSummary, mixed_train_epoch
from remcil.training.method import MethodAdapter, NullMethod
from remcil.training.optimizer import build_optimizer
from remcil.training.rng import capture_rng_state, restore_rng_state
from remcil.training.scheduler import build_scheduler
from remcil.training.stage_transition import prepare_model_for_stage

LOGGER = logging.getLogger(__name__)


class RunnerError(RuntimeError):
    """Raised when a run violates the run contract."""


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class RunConfig:
    """Everything that defines a run, apart from the data and the method."""

    run_id: str
    output_dir: str
    model_config: ModelConfig
    optimizer: OptimizerConfig
    epochs_per_stage: int
    batch_size: Any = 2  # int or per-source mapping
    base_data_order_seed: int = 0
    model_init_seed: int = 0
    head_init_seed: int = 0
    warmup_ratio: float = 0.1
    min_lr_ratio: float = 0.0
    drop_last: bool = False
    device: str = "cpu"
    save_resume_every_epoch: bool = True
    run_tier: str = "pilot"
    release_freeze: Optional[str] = None
    t0_import: Optional[str] = None

    def __post_init__(self) -> None:
        if self.run_tier not in {"pilot", "qualification", "formal"}:
            raise RunnerError(f"unknown run tier: {self.run_tier}")
        if not self.run_id:
            raise RunnerError("run_id must be non-empty")
        if self.epochs_per_stage < 1:
            raise RunnerError("epochs_per_stage must be >= 1")
        if not (0.0 <= self.warmup_ratio < 1.0):
            raise RunnerError("warmup_ratio must be in [0, 1)")
        if not (0.0 <= self.min_lr_ratio <= 1.0):
            raise RunnerError("min_lr_ratio must be in [0, 1]")

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "run_tier": self.run_tier,
            "release_freeze": self.release_freeze,
            **({"t0_import": self.t0_import} if self.t0_import else {}),
            "model_config": model_config_to_dict(self.model_config),
            "optimizer": {
                "name": self.optimizer.name,
                "learning_rate": self.optimizer.learning_rate,
                "weight_decay": self.optimizer.weight_decay,
                "betas": list(self.optimizer.betas),
                "eps": self.optimizer.eps,
            },
            "epochs_per_stage": self.epochs_per_stage,
            "batch_size": (
                dict(self.batch_size)
                if isinstance(self.batch_size, Mapping)
                else self.batch_size
            ),
            "base_data_order_seed": self.base_data_order_seed,
            "model_init_seed": self.model_init_seed,
            "head_init_seed": self.head_init_seed,
            "warmup_ratio": self.warmup_ratio,
            "min_lr_ratio": self.min_lr_ratio,
            "drop_last": self.drop_last,
            "device": self.device,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "RunConfig":
        """Build a RunConfig from a JSON-compatible mapping.

        Unknown keys are rejected: a misspelled hyperparameter that silently
        fell back to a default would make two runs incomparable while their
        config hashes still differed for the wrong reason.
        """
        from remcil.models.config import model_config_from_dict

        allowed = {
            "run_id",
            "output_dir",
            "model_config",
            "optimizer",
            "epochs_per_stage",
            "batch_size",
            "base_data_order_seed",
            "model_init_seed",
            "head_init_seed",
            "warmup_ratio",
            "min_lr_ratio",
            "drop_last",
            "device",
            "save_resume_every_epoch",
            "run_tier",
            "release_freeze",
            "t0_import",
        }
        extra = set(data) - allowed
        if extra:
            raise RunnerError(f"unknown run config field(s): {sorted(extra)}")
        for required in (
            "run_id",
            "output_dir",
            "model_config",
            "optimizer",
            "epochs_per_stage",
        ):
            if required not in data:
                raise RunnerError(f"run config is missing {required!r}")

        optimizer_raw = dict(data["optimizer"])
        if "betas" in optimizer_raw:
            optimizer_raw["betas"] = tuple(optimizer_raw["betas"])
        kwargs = {
            k: v for k, v in data.items() if k not in ("model_config", "optimizer")
        }
        return cls(
            model_config=model_config_from_dict(data["model_config"]),
            optimizer=OptimizerConfig(**optimizer_raw),
            **kwargs,
        )

    @property
    def config_sha256(self) -> str:
        """Hash of everything except the run id and the output location.

        Two runs of different methods must share this hash; that is what makes
        "the only free variable is the method" checkable rather than asserted.
        """
        payload = self.to_dict()
        payload.pop("run_id")
        return sha256_hex(canonical_json_bytes(payload))


@dataclass
class StageContext:
    """What a method adapter can see during one stage."""

    spec: ProtocolSpec
    stage: str
    stage_index: int
    model: Any
    optimizer: Any
    scheduler: Any
    steps_per_epoch: int
    epochs: int
    source_checkpoint_path: Optional[str]
    source_model_state_sha256: Optional[str]
    output_dir: Path
    device: torch.device
    #: builds a fresh, deterministic, unshuffled pass over this stage's own
    #: training data, one loader per source. Supplied by the runner; ``None``
    #: only when a ``StageContext`` is constructed by hand in a test.
    estimation_loader_factory: Optional[Callable[[], Dict[str, Any]]] = None

    def train_source_loaders(self) -> Dict[str, Any]:
        """One deterministic full pass over this stage's training data, per source.

        Two of the six methods (EWC and MAS) have to sweep the stage's own data
        once more at the end of the stage, at the stage-final parameters, to
        estimate a per-parameter importance. Without this they would have to
        hold the samples they saw during training, which at CT-volume scale is
        not a real option -- so the data has to reach them from here.

        Three properties make this safe to call from a method hook:

        * **Unshuffled.** A sum of per-sample contributions does not depend on
          visiting order, so no shuffle is needed -- and because no shuffle is
          needed, no data-order seed is consumed and this stream cannot collide
          with, or perturb, the training epochs' data order.
        * **Per source, in protocol order, complete.** Every training sample of
          every source appears exactly once. This is deliberately *not* the
          mixed anchor/companion loader used for training, which pairs sources
          per step and would visit a companion's samples an arbitrary number of
          times.
        * **Read-only.** Building and draining it touches no global RNG, no
          model, no optimizer and no scheduler.

        Batches arrive on the CPU, like any other batch out of a loader; the
        caller moves them with :mod:`remcil.training.device`.
        """
        if self.estimation_loader_factory is None:
            raise RunnerError(
                f"stage {self.stage!r} was given no estimation loader factory, "
                "so this stage's training data cannot be swept again"
            )
        return self.estimation_loader_factory()

    @property
    def previous_stages(self) -> Tuple[str, ...]:
        return self.spec.previous_stage_names(self.stage)

    @property
    def is_first_stage(self) -> bool:
        return self.spec.is_first_stage(self.stage)

    @property
    def total_steps(self) -> int:
        return self.steps_per_epoch * self.epochs


@dataclass
class StageResult:
    stage: str
    head_num_classes: int
    steps_per_epoch: int
    epochs: int
    start_epoch: int
    epochs_run: int
    optimizer_steps: int
    optimizer_steps_this_process: int
    epoch_summaries: List[EpochSummary]
    canonical_checkpoint_path: str
    canonical_model_state_sha256: str
    source_model_state_sha256: Optional[str]
    evaluation: Optional[StageEvaluation]
    #: the same measurements on the dev cohort, when the provider has one.
    #: Hyperparameters are chosen from these and never from ``evaluation``.
    dev_evaluation: Optional[StageEvaluation] = None

    def to_dict(self) -> dict:
        return {
            "stage": self.stage,
            "head_num_classes": self.head_num_classes,
            "steps_per_epoch": self.steps_per_epoch,
            "epochs": self.epochs,
            "start_epoch": self.start_epoch,
            "epochs_run": self.epochs_run,
            "optimizer_steps": self.optimizer_steps,
            "optimizer_steps_this_process": self.optimizer_steps_this_process,
            "canonical_checkpoint": self.canonical_checkpoint_path,
            "dev_evaluation": (
                None if self.dev_evaluation is None else self.dev_evaluation.to_dict()
            ),
            "canonical_model_state_sha256": self.canonical_model_state_sha256,
            "source_model_state_sha256": self.source_model_state_sha256,
            "epochs_detail": [
                {
                    "objective_mean": s.objective_mean,
                    "current_loss_mean": s.current_loss_mean,
                    "per_source_loss_mean": {n: v for n, v in s.per_source_loss_mean},
                    "num_steps": s.num_steps,
                    "num_samples": s.num_samples,
                    "per_source_sample_exposures": dict(s.per_source_sample_exposures),
                    "per_source_unique_samples": dict(s.per_source_unique_samples),
                    "per_source_unique_patients": dict(s.per_source_unique_patients),
                    "per_source_zero_supervision_presentations": dict(s.per_source_zero_supervision_presentations),
                    "per_source_valid_label_decisions": dict(s.per_source_valid_label_decisions),
                    "total_valid_labels": s.total_valid_labels,
                    "degenerate_step_count": {n: v for n, v in s.degenerate_step_count},
                    "extra_loss_mean": s.extra_loss_mean,
                    "num_steps_with_extra": s.num_steps_with_extra,
                    "regularization_ratio": s.regularization_ratio,
                }
                for s in self.epoch_summaries
            ],
            "evaluation": (
                None if self.evaluation is None else self.evaluation.to_dict()
            ),
        }


@dataclass
class RunResult:
    run_id: str
    protocol_id: str
    protocol_sha256: str
    config_sha256: str
    architecture_sha256: str
    method_name: str
    stages: List[StageResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "protocol_id": self.protocol_id,
            "protocol_sha256": self.protocol_sha256,
            "config_sha256": self.config_sha256,
            "architecture_sha256": self.architecture_sha256,
            "method_name": self.method_name,
            "stages": [s.to_dict() for s in self.stages],
        }

    @property
    def stage_anchors(self) -> Dict[str, str]:
        """Per-stage canonical ``model_state_sha256`` (the fairness anchors)."""
        return {s.stage: s.canonical_model_state_sha256 for s in self.stages}


# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
class RunLayout:
    """Where a run's artifacts live."""

    def __init__(self, output_dir, run_id: str):
        self.root = Path(output_dir) / run_id

    @property
    def checkpoints(self) -> Path:
        return self.root / "checkpoints"

    @property
    def reports(self) -> Path:
        return self.root / "reports"

    def canonical(self, stage: str) -> Path:
        return self.checkpoints / f"canonical_{stage}.pt"

    def resume(self, stage: str) -> Path:
        return self.checkpoints / f"resume_{stage}.pt"

    def complete(self, stage: str) -> Path:
        """Full state AFTER stage consolidation; canonical is model-only."""
        return self.checkpoints / f"complete_{stage}.pt"

    def method_state(self, stage: str, version=None) -> Path:
        """Where a large method state lives, beside the resume checkpoint."""
        suffix = "" if version is None else f"_v{version}"
        return self.checkpoints / f"method_state_{stage}{suffix}.pt"

    def stage_report(self, stage: str) -> Path:
        return self.reports / f"stage_{stage}.json"

    @property
    def manifest(self) -> Path:
        return self.root / "run_manifest.json"

    def prepare(self) -> None:
        self.checkpoints.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------
def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    import os
    import tempfile

    descriptor, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True, ensure_ascii=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


from remcil.training.run_lock import exclusive_run


class ContinualRunner:
    """Drives one method through every stage of one protocol."""

    def __init__(
        self,
        spec: ProtocolSpec,
        config: RunConfig,
        provider: StageDataProvider,
        method: Optional[MethodAdapter] = None,
        protocol_path: Optional[str] = None,
        data_config: Optional[Mapping[str, Any]] = None,
    ):
        self.spec = spec
        self.config = config
        self.provider = provider
        self.method = method if method is not None else NullMethod()
        self.protocol_path = protocol_path
        self.layout = RunLayout(config.output_dir, config.run_id)
        self.device = torch.device(config.device)
        from remcil.training.runtime import configure_runtime
        configure_runtime(config)
        self._history: List[Tuple[str, Sequence[ClassAP]]] = []
        #: the dev cohort's own history, kept strictly apart from the test
        #: history so that a dev measurement can never leak into a test metric
        self._dev_history: List[Tuple[str, Sequence[ClassAP]]] = []
        #: stage -> (state_version, sha256 of the written file), so that a state
        #: which has not changed is not written again
        self._method_state_written: Dict[str, Tuple[int, Optional[str]]] = {}
        #: the pre-flight quarantine report, so the run manifest records what
        #: the budget looked like before a single sample was served
        self._quarantine_preflight: Optional[dict] = None
        self._admitted = False
        self._data_config = dict(data_config) if data_config is not None else None
        self._identity = None
        self._run_peak_vram = 0

    # -- helpers ----------------------------------------------------------
    def _build_loader(self, stage: str, epoch: int):
        datasets = self.provider.train_datasets(stage)
        check_sources(self.spec, datasets, f"train_datasets({stage!r})")
        if self.spec.source_sampling.exposure_by_stage:
            from remcil.data.exposure import ExposureLoader
            return ExposureLoader(self.spec, datasets, stage,
                                  {g:self._source_batch_size(g) for g in self.spec.source_names},
                                  epoch_order_seed(self.config.base_data_order_seed, epoch), self.config.drop_last)
        return build_mixed_stage_loader(
            self.spec,
            datasets,
            batch_size=self.config.batch_size,
            shuffle=True,
            data_order_seed=epoch_order_seed(self.config.base_data_order_seed, epoch),
            drop_last=self.config.drop_last,
        )

    def _estimation_loaders(self, stage: str) -> Dict[str, Any]:
        """Per-source, unshuffled, complete loaders over ``stage``'s training data.

        See :meth:`StageContext.train_source_loaders` for why this stream is
        unshuffled and per-source rather than the mixed training loader.
        """
        datasets = self.provider.train_datasets(stage)
        check_sources(self.spec, datasets, f"train_datasets({stage!r})")
        return {
            name: build_source_loader(
                datasets[name],
                batch_size=self._source_batch_size(name),
                shuffle=False,
                drop_last=False,
            )
            for name in self.spec.source_names
        }

    def _source_batch_size(self, source: str) -> int:
        size = self.config.batch_size
        if isinstance(size, Mapping):
            return int(size[source])
        return int(size)

    def _method_state_for_resume(self, stage: str):
        """How this epoch's resume checkpoint should carry the method state.

        Returns ``(inline_state, reference)``, exactly one of which is not
        ``None`` (or both ``None`` when the method has no state).

        A method that does not implement ``state_version`` gets the original
        behaviour: its state is embedded in every resume checkpoint. A method
        that does implement it -- because its state is large -- has that state
        written to its own file only when the version changes, and the resume
        checkpoint then references the file. See
        ``docs/migration/smoke_real_architecture.md`` for the measurements that
        made this necessary.
        """
        version = self.method.state_version()
        if version is None:
            return self.method.checkpoint_state_dict(), None

        written = self._method_state_written.get(stage)
        if written is None or written[0] != version:
            state = self.method.checkpoint_state_dict()
            if state is None:
                self._method_state_written[stage] = (version, None)
            else:
                digest = save_method_state(str(self.layout.method_state(stage, version)), state)
                self._method_state_written[stage] = (version, digest)

        _, digest = self._method_state_written[stage]
        if digest is None:
            return None, None
        return None, {
            "path": self.layout.method_state(stage, version).name,
            "sha256": digest,
            "version": version,
        }

    def _scheduler_config(self, steps_per_epoch: int) -> SchedulerConfig:
        total = steps_per_epoch * self.config.epochs_per_stage
        warmup = int(total * self.config.warmup_ratio)
        return SchedulerConfig(
            total_steps=total,
            warmup_steps=min(warmup, total),
            min_lr_ratio=self.config.min_lr_ratio,
        )

    def _load_stage_start_model(self, stage: str, *, restore_method: bool = True):
        """The model a stage starts from, plus its provenance."""
        if self.spec.is_first_stage(stage):
            model = build_initial_model(
                self.config.model_config,
                self.spec.cumulative_head_size(stage),
                model_init_seed=self.config.model_init_seed,
                head_init_seed=self.config.head_init_seed,
            )
            return model, None, None

        previous = self.spec.stage_names[self.spec.stage_index(stage) - 1]
        path = self.layout.canonical(previous)
        if not path.exists():
            raise RunnerError(
                f"stage {stage!r} needs the canonical checkpoint of stage "
                f"{previous!r}, which does not exist at {path}"
            )
        loaded = load_for_stage(str(path), self.spec, stage)
        self._check_checkpoint_identity(loaded)
        if restore_method:
            complete_path = self.layout.complete(previous)
            if not complete_path.exists():
                raise RunnerError(f"next-stage recovery requires {complete_path}; canonical is model-only")
            complete = load_checkpoint(complete_path, self.spec, expected_kind=RESUME_KIND,
                                       expected_stage=previous)
            self._check_checkpoint_identity(complete)
            if not complete.consolidation_complete or complete.model_state_sha256 != loaded.model_state_sha256:
                raise RunnerError("previous stage complete state disagrees with canonical")
            if complete.method_name != self.method.name:
                raise RunnerError("previous complete snapshot belongs to another method")
            self.method.load_state_dict(complete.method_state)
            restore_rng_state(complete.rng_state)
        return loaded.model, str(path), loaded.model_state_sha256

    # -- stage ------------------------------------------------------------
    @exclusive_run
    def run_stage(self, stage: str, *, allow_resume: bool = True) -> StageResult:
        self._check_formal_output_reuse(allow_resume, stage)
        self._admit()
        self.layout.prepare()
        import time
        stage_started = time.monotonic()
        if self.device.type == "cuda": torch.cuda.reset_peak_memory_stats(self.device)

        if (self.spec.is_first_stage(stage) and self.config.t0_import
                and not self.layout.complete(stage).exists() and not self.layout.resume(stage).exists()):
            from remcil.compensation.t0 import import_t0
            import_t0(self)

        resume_path = (self.layout.complete(stage) if allow_resume and self.layout.complete(stage).exists()
                       else self.layout.resume(stage))
        loaded = (load_checkpoint(resume_path, self.spec, expected_kind=RESUME_KIND)
                  if allow_resume and resume_path.exists() else None)
        consolidation_complete = bool(loaded and loaded.consolidation_complete)
        if loaded is not None:
            if loaded.current_stage != stage:
                raise RunnerError(f"resume checkpoint is for {loaded.current_stage}, not {stage}")
            self._check_checkpoint_identity(loaded)
            if loaded.method_name != self.method.name:
                raise RunnerError("resume snapshot belongs to another method")
        if resume_path == self.layout.complete(stage) and not consolidation_complete:
            raise RunnerError("complete checkpoint lacks completed consolidation")
        model, source_path, source_hash = self._load_stage_start_model(stage, restore_method=loaded is None)
        prepare_model_for_stage(model, self.spec, stage)
        model = (loaded.model if loaded is not None else model).to(device=self.device)

        if consolidation_complete:
            if loaded.epoch != self.config.epochs_per_stage:
                raise RunnerError("completed stage has a different epoch budget")
            steps_per_epoch, remainder = divmod(loaded.scheduler_state["total_steps"], self.config.epochs_per_stage)
            if remainder or loaded.global_step != loaded.scheduler_state["total_steps"]:
                raise RunnerError("completed stage has an incomplete update budget")
        else:
            steps_per_epoch = len(self._build_loader(stage, 0))
        if steps_per_epoch == 0:
            raise RunnerError(f"stage {stage!r} yields no training steps")

        if self.spec.source_sampling.exposure_by_stage:
            model._current_microbatch_size = {g:self._source_batch_size(g) for g in self.spec.source_names}
        optimizer = build_optimizer(model, self.config.optimizer)
        scheduler = build_scheduler(optimizer, self._scheduler_config(steps_per_epoch))

        start_epoch = 0
        if loaded is not None:
            loaded.restore_runtime(optimizer, scheduler)
            self.method.load_state_dict(loaded.method_state)
            start_epoch = int(loaded.epoch or 0)
            self._record_progress("resumed", stage, start_epoch, scheduler.current_step,
                                  checkpoint=str(resume_path), consolidation_complete=consolidation_complete)

        ctx = StageContext(
            spec=self.spec,
            stage=stage,
            stage_index=self.spec.stage_index(stage),
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            steps_per_epoch=steps_per_epoch,
            epochs=self.config.epochs_per_stage,
            source_checkpoint_path=source_path,
            source_model_state_sha256=source_hash,
            output_dir=self.layout.root,
            device=self.device,
            estimation_loader_factory=lambda: self._estimation_loaders(stage),
        )
        if not consolidation_complete:
            self.method.on_stage_start(ctx)
        self._record_progress("training", stage, start_epoch, scheduler.current_step)

        summaries: List[EpochSummary] = []
        for epoch in range(start_epoch, self.config.epochs_per_stage):
            import time
            epoch_started = time.monotonic()
            loader = self._build_loader(stage, epoch)
            summary = mixed_train_epoch(
                model,
                loader,
                optimizer,
                self.spec,
                scheduler=scheduler,
                stage=stage,
                extra_loss_fn=self.method.extra_loss,
                post_step_fn=self.method.post_step,
                step_adapter=self.method,
            )
            summaries.append(summary)
            # Persist measured counters before publishing this epoch's recovery
            # point. Repeated attempts are reconciled by run/stage/epoch, not summed.
            self._record_progress("epoch_supervision_counts", stage, epoch + 1, scheduler.current_step,
                                  source_sample_exposures=dict(summary.per_source_sample_exposures),
                                  source_zero_supervision_presentations=dict(summary.per_source_zero_supervision_presentations),
                                  source_valid_label_decisions=dict(summary.per_source_valid_label_decisions))
            # the method updates its state first, so the resume checkpoint that
            # follows captures the state as of the end of this epoch
            self.method.on_epoch_end(ctx, epoch)
            if self.config.save_resume_every_epoch:
                self._save_recovery(ctx, epoch + 1, self.layout.resume(stage), complete=False)

            self._record_progress("epoch_complete", stage, epoch + 1, scheduler.current_step,
                                  current_loss=summary.current_loss_mean, objective=summary.objective_mean,
                                  extra_loss=summary.extra_loss_mean, regularization_ratio=summary.regularization_ratio,
                                  source_losses=dict(summary.per_source_loss_mean),
                                  source_sample_exposures=dict(summary.per_source_sample_exposures),
                                  source_unique_samples=dict(summary.per_source_unique_samples),
                                  source_unique_patients=dict(summary.per_source_unique_patients),
                                  source_zero_supervision_presentations=dict(summary.per_source_zero_supervision_presentations),
                                  source_valid_label_decisions=dict(summary.per_source_valid_label_decisions),
                                  wall_seconds=time.monotonic() - epoch_started)

        if not consolidation_complete:
            self._record_progress("consolidating", stage, self.config.epochs_per_stage, scheduler.current_step)
            self.method.on_stage_end(ctx)
        quarantine_check = getattr(self.provider, "assert_quarantine_within_budget", None)
        if quarantine_check is not None:
            quarantine_check()

        if not consolidation_complete:
            self._save_recovery(ctx, self.config.epochs_per_stage, self.layout.complete(stage), complete=True)
            self._record_progress("consolidation_complete", stage, self.config.epochs_per_stage, scheduler.current_step)

        canonical_path = self.layout.canonical(stage)
        save_canonical_checkpoint(
            str(canonical_path),
            model=model,
            spec=self.spec,
            current_stage=stage,
            model_init_seed=self.config.model_init_seed,
            head_init_seed=self.config.head_init_seed,
            method_name=self.method.name,
            protocol_path=self.protocol_path,
            run_provenance=self._identity,
        )
        canonical_hash = model_state_sha256(
            {k: v.detach().cpu() for k, v in model.state_dict().items()}
        )

        self._record_progress("evaluating", stage, self.config.epochs_per_stage, scheduler.current_step)
        self._restore_evaluation_history(stage)
        evaluation = self._evaluate(model, stage)
        dev_evaluation = self._evaluate_dev(model, stage)
        from remcil.evaluation.cell_metrics import save_cell_metrics
        save_cell_metrics(self.layout.root,self.spec,stage,"test")
        if dev_evaluation is not None: save_cell_metrics(self.layout.root,self.spec,stage,"dev")

        result = StageResult(
            stage=stage,
            head_num_classes=model.head.num_classes,
            steps_per_epoch=steps_per_epoch,
            epochs=self.config.epochs_per_stage,
            start_epoch=start_epoch,
            epochs_run=len(summaries),
            # the contractual per-stage budget, identical for every method,
            # whether or not this particular process was resumed
            optimizer_steps=steps_per_epoch * self.config.epochs_per_stage,
            optimizer_steps_this_process=sum(s.num_optimizer_steps for s in summaries),
            epoch_summaries=summaries,
            canonical_checkpoint_path=str(canonical_path),
            canonical_model_state_sha256=canonical_hash,
            source_model_state_sha256=source_hash,
            evaluation=evaluation,
            dev_evaluation=dev_evaluation,
        )
        _write_json(self.layout.stage_report(stage), result.to_dict())
        peak = torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
        self._run_peak_vram = max(self._run_peak_vram, peak)
        resource = {"stage":stage,"wall_seconds_this_process":time.monotonic()-stage_started,
                    "peak_vram_bytes":peak,"start_epoch":start_epoch,"optimizer_steps_this_process":result.optimizer_steps_this_process,
                    "method_state_tensor_bytes":None}
        # Count representation tensors without mutating or serializing a checkpoint.
        if hasattr(self.method,"online_memory_bytes"):
            resource["method_state_tensor_bytes"]=self.method.online_memory_bytes()
            resource["current_statistics_teacher_costs"]="diagnostics/cr_events.jsonl"
            resource.update(self.method.resource_summary(self.layout.root,stage))
        _write_json(self.layout.root / "reports" / f"resources_{stage}.json", resource)
        return result

    def _save_recovery(self, ctx, epoch, path, *, complete):
        state, reference = self._method_state_for_resume(ctx.stage)
        save_resume_checkpoint(
            path, model=ctx.model, spec=self.spec, current_stage=ctx.stage,
            model_init_seed=self.config.model_init_seed, head_init_seed=self.config.head_init_seed,
            optimizer=ctx.optimizer, scheduler=ctx.scheduler, rng_state=capture_rng_state(),
            epoch=epoch, global_step=ctx.scheduler.current_step, method_name=self.method.name,
            method_state=state, method_state_ref=reference,
            method_runtime_state=self.method.checkpoint_runtime_state_dict(),
            consolidation_complete=complete, protocol_path=self.protocol_path, run_provenance=self._identity,
        )

    def _restore_evaluation_history(self, stage):
        """Read saved metrics for direct stage-boundary continuation, never train images."""
        from remcil.evaluation.average_precision import PerClassAP
        previous = self.spec.stage_names[:self.spec.stage_index(stage)]
        for split, attribute in (("test", "_history"), ("dev", "_dev_history")):
            existing = dict(getattr(self, attribute))
            restored = []
            for old in previous:
                if old in existing:
                    restored.append((old, existing[old]))
                    continue
                path = self.layout.root / "metrics" / f"{split}_{old}_summary.json"
                details_path = path.with_name(f"{split}_{old}_per_class.json")
                if not path.exists() and split == "dev":
                    continue
                if not path.exists() or not details_path.exists():
                    raise RunnerError(f"stage continuation requires prior evaluation history at {path}")
                summary = json.loads(path.read_text())
                details = {(d["source"], d["class_id"]): d for d in json.loads(details_path.read_text())}
                if summary["stage"] != old or [c["class_index"] for c in summary["per_class"]] != list(self.spec.seen_class_indices(old)):
                    raise RunnerError("saved evaluation history does not match protocol class order")
                classes = []
                for c in summary["per_class"]:
                    parts = []
                    for source, value in c["per_source"].items():
                        d = details[source, c["class_index"]]
                        if d["AP"] != value:
                            raise RunnerError("saved evaluation history disagrees with per-source AP")
                        parts.append((source, PerClassAP(c["class_index"], value,
                            d["positive"] + d["negative"], d["positive"], d["negative"], True, None)))
                    classes.append(ClassAP(c["class_index"], c["average_precision"], tuple(parts), tuple(n for n, _ in parts)))
                restored.append((old, tuple(classes)))
            setattr(self, attribute, restored)

    def _record_progress(self, phase, stage, epoch, global_step, **details):
        from remcil.training.provenance import append_event
        event = {"run_id": self.config.run_id, "run_tier": self.config.run_tier,
                 "method": self.method.name, "event_type": phase, "status": "RUNNING",
                 "stage": stage, "epoch": epoch, "global_step": global_step, **details}
        _write_json(self.layout.root / "status.json", event)
        append_event(Path(self.config.output_dir) / "registry.jsonl", event)
        LOGGER.info("run progress: %s", json.dumps(event, allow_nan=False))

    def _save_evaluation_outputs(self, predictions, stage, split):
        from remcil.evaluation.artifacts import save_predictions

        details = save_predictions(
            predictions, self.spec,
            self.layout.root / "predictions" / f"{split}_{stage}.parquet", split,
        )
        _write_json(self.layout.root / "metrics" / f"{split}_{stage}_per_class.json", details)

    def _evaluate(self, model, stage: str) -> StageEvaluation:
        loaders = self.provider.eval_loaders(stage)
        check_sources(self.spec, loaders, f"eval_loaders({stage!r})")
        predictions = collect_stage_predictions(model, self.spec, loaders, stage)
        self._save_evaluation_outputs(predictions, stage, "test")
        report = evaluate_stage(self.spec, stage, predictions, history=self._history)
        _write_json(self.layout.root / "metrics" / f"test_{stage}_summary.json", report.to_dict())
        if not self.spec.is_first_stage(stage) and report.forgetting is None:
            raise RunnerError(
                f"stage {stage!r} produced no forgetting measurement; the run's "
                "stage history is incomplete"
            )
        self._history.append(report.history_entry())
        return report

    def _evaluate_dev(self, model, stage: str) -> Optional[StageEvaluation]:
        """The same measurements on the dev cohort, if the provider has one.

        Kept in its own history, so a dev number can never reach a test metric.
        A provider without a dev cohort returns ``None`` and the run is a
        development run, not a formal one (D-D12).
        """
        loaders = self.provider.dev_loaders(stage)
        if loaders is None:
            return None
        check_sources(self.spec, loaders, f"dev_loaders({stage!r})")
        predictions = collect_stage_predictions(model, self.spec, loaders, stage)
        self._save_evaluation_outputs(predictions, stage, "dev")
        report = evaluate_stage(
            self.spec, stage, predictions, history=self._dev_history
        )
        _write_json(self.layout.root / "metrics" / f"dev_{stage}_summary.json", report.to_dict())
        self._dev_history.append(report.history_entry())
        return report

    # -- run --------------------------------------------------------------
    def preflight_quarantine(self) -> Optional[dict]:
        """Check the quarantine budget against the manifests before stage 0.

        The ceiling is a circuit breaker, and a breaker that only trips halfway
        through the twelfth epoch has already cost the thing it was protecting.
        Every input this check needs -- declared rows, observed positives, and
        WP-7's per-row ``qc_status`` verdict -- is already in the manifests the
        run is about to read, so the check reads no image and costs one Parquet
        pass. A provider that cannot pre-flight (the synthetic one) returns
        ``None`` and the end-of-stage check still applies.

        Warning-band lines are logged at WARNING rather than raised: the band is
        a gradient in front of the cliff, not a second cliff. They also go into
        the run manifest, so "the run said so at the time" is recoverable.
        """
        check = getattr(self.provider, "preflight_quarantine", None)
        if check is None:
            self._quarantine_preflight = None
            return None
        report = check()
        for line in report.get("warnings", ()):
            LOGGER.warning("quarantine warning band: %s", line)
        self._quarantine_preflight = report
        return report

    def _check_checkpoint_identity(self, loaded):
        if self.config.run_tier == "formal":
            from remcil.training.provenance import check_identity
            if loaded.run_provenance is None:
                raise RunnerError("formal checkpoint has no recorded run identity")
            check_identity(loaded.run_provenance, self._identity)

    def _check_formal_output_reuse(self, allow_resume, stage=None):
        if self.config.run_tier != "formal" or not self.layout.root.exists():
            return
        status = self.layout.root / "status.json"
        if status.exists() and json.loads(status.read_text()).get("status") == "COMPLETED":
            raise RunnerError("completed formal outputs are immutable; use the offline evaluator or a new run ID")
        occupied = (any(self.layout.root.iterdir()) if stage is None else
                    self.layout.canonical(stage).exists() or self.layout.resume(stage).exists() or self.layout.complete(stage).exists())
        if occupied and not allow_resume:
            raise RunnerError("cannot restart over existing formal outputs; resume or allocate a new run ID")

    def _admit(self):
        if self._admitted:
            return
        import os
        from remcil.training.provenance import run_identity, check_identity, validate_freeze

        if int(os.environ.get("WORLD_SIZE", "1")) != 1:
            raise RunnerError("This runner supports one process; distributed training/evaluation is not implemented")
        self._identity = run_identity(
            self.spec, self.config, self.method,
            self._data_config if self._data_config is not None else self.provider.describe(),
        )
        if self.config.run_tier == "formal":
            admission = getattr(self.provider, "assert_formal_ready", None)
            if admission is None:
                raise RunnerError("formal runs require a verified manifest data provider")
            admission()
            validate_freeze(self.config.release_freeze, self._identity)
            path = self.layout.root / "provenance.json"
            if path.exists():
                check_identity(json.loads(path.read_text()), self._identity)
            elif self.layout.root.exists() and any(self.layout.root.iterdir()):
                raise RunnerError("existing formal output has no verifiable provenance; use a new run ID")
        self.preflight_quarantine()
        self._admitted = True

    @exclusive_run
    def run(self, *, allow_resume: bool = True) -> RunResult:
        """Run every stage with immutable identity and append-only lifecycle records."""
        import time
        from remcil.training.provenance import append_event, environment

        self._check_formal_output_reuse(allow_resume)
        self._admit()
        self.layout.prepare()
        _write_json(self.layout.root / "provenance.json", self._identity)
        _write_json(self.layout.root / "environment.json", environment())
        _write_json(self.layout.root / "resolved_config.json", {
            "run": self.config.to_dict(), "data": self._identity["data_config"],
            "method": self._identity["method_hyperparameters"],
        })
        registry = Path(self.config.output_dir) / "registry.jsonl"
        base = {**self._identity, "run_root": str(self.layout.root), **environment(),
                "artifact_locations": {name: str(self.layout.root / name) for name in
                                       ("checkpoints", "predictions", "metrics", "reports")},
                "visualization": None}
        append_event(registry, {**base, "event_type": "start", "status": "RUNNING"})
        started = time.monotonic()
        result = RunResult(
            run_id=self.config.run_id,
            protocol_id=self.spec.protocol_id,
            protocol_sha256=self.spec.protocol_sha256,
            config_sha256=self.config.config_sha256,
            architecture_sha256=architecture_sha256(self.config.model_config),
            method_name=self.method.name,
        )
        try:
            for stage in self.spec.stage_names:
                result.stages.append(self.run_stage(stage, allow_resume=allow_resume))
                _write_json(self.layout.manifest, self._manifest(result))
                append_event(registry, {**base, "event_type": "stage_complete", "stage": stage,
                                       "checkpoint": str(self.layout.canonical(stage))})
            status = {"status": "COMPLETED", "wall_seconds": time.monotonic() - started,
                      "peak_vram_bytes": self._run_peak_vram if self.device.type == "cuda" else None}
            _write_json(self.layout.root / "status.json", status)
            append_event(registry, {**base, "event_type": "complete", **status})
        except Exception as error:
            import traceback
            status = {"status": "FAILED", "wall_seconds": time.monotonic() - started,
                      "error": str(error), "traceback": traceback.format_exc()}
            _write_json(self.layout.root / "status.json", status)
            append_event(registry, {**base, "event_type": "failed", **status})
            raise
        return result

    def _manifest(self, result: RunResult) -> dict:
        payload = result.to_dict()
        payload["run_tier"] = self.config.run_tier
        payload["eligible_for_main_table"] = self.config.run_tier == "formal" and len(result.stages) == len(self.spec.stage_names)
        payload["protocol_snapshot"] = self.spec.to_dict()
        payload["config"] = self.config.to_dict()
        payload["data_provider"] = self.provider.describe()
        if self._quarantine_preflight is not None:
            payload["quarantine_preflight"] = self._quarantine_preflight
        payload["method"] = self.method.describe()
        payload["stage_anchors"] = result.stage_anchors
        return payload


# ---------------------------------------------------------------------------
# Config-driven run plan
# ---------------------------------------------------------------------------
RUN_PLAN_SCHEMA_VERSION = 1

_PLAN_KEYS = frozenset({"schema_version", "protocol", "run", "data"})


@dataclass(frozen=True)
class RunPlan:
    """A complete, file-driven description of a run except for the method.

    The method is supplied by the caller (or, later, by the CLI) rather than
    named in the plan file, so that one plan file can be used verbatim for every
    baseline -- which is precisely what makes "the only free variable is the
    method" reproducible from configuration.
    """

    spec: ProtocolSpec
    config: RunConfig
    data: Dict[str, Any]
    protocol_path: str
    #: directory relative paths in the ``data`` block resolve against, so a
    #: plan file stays portable between the repository and a run directory
    base_dir: Optional[str] = None

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], base_dir=None) -> "RunPlan":
        # An unknown *setting* is rejected, because a silently ignored one is a
        # silently wrong experiment. A key starting with "_" is unambiguously
        # not a setting, so it is allowed and ignored -- these files need room
        # to say what they are for, and configs/core/ already uses "_comment".
        extra = {key for key in data if not key.startswith("_")} - _PLAN_KEYS
        if extra:
            raise RunnerError(f"unknown run plan field(s): {sorted(extra)}")
        for required in sorted(_PLAN_KEYS):
            if required not in data:
                raise RunnerError(f"run plan is missing {required!r}")
        if data["schema_version"] != RUN_PLAN_SCHEMA_VERSION:
            raise RunnerError(
                f"unsupported run plan schema_version {data['schema_version']!r}; "
                f"supported: {RUN_PLAN_SCHEMA_VERSION}"
            )
        protocol_path = Path(data["protocol"])
        if base_dir is not None and not protocol_path.is_absolute():
            protocol_path = Path(base_dir) / protocol_path
        spec = ProtocolSpec.from_json(protocol_path)
        return cls(
            base_dir=None if base_dir is None else str(base_dir),
            spec=spec,
            config=RunConfig.from_dict(data["run"]),
            data=dict(data["data"]),
            protocol_path=str(protocol_path),
        )

    @classmethod
    def from_json(cls, path, base_dir=None) -> "RunPlan":
        """Load a plan, resolving a relative ``protocol`` path sensibly.

        A plan's ``protocol`` is normally written relative to the repository
        root (``configs/protocols/...``), but the plan file itself can live
        anywhere -- a scratch directory during a sweep, a mounted results
        volume. So rather than assuming a fixed depth, the base directory is
        the first ancestor of the plan under which the referenced protocol
        actually exists. ``base_dir`` overrides the search.
        """
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        if base_dir is None:
            base_dir = cls._locate_base_dir(path, data.get("protocol"))
        return cls.from_dict(data, base_dir=base_dir)

    @staticmethod
    def _locate_base_dir(path: Path, protocol) -> Path:
        directory = path.resolve().parent
        if not isinstance(protocol, str) or Path(protocol).is_absolute():
            return directory
        for candidate in [directory, *directory.parents]:
            if (candidate / protocol).exists():
                return candidate
        # nothing matched: return the plan's own directory so that the error
        # names a path the caller can actually check
        return directory

    def build_provider(self):
        """Instantiate the data provider named in the plan's ``data`` block."""
        from remcil.training.data_provider import SyntheticDataProvider

        block = dict(self.data)
        provider = block.pop("provider", None)
        if provider == "synthetic":
            shapes = block.pop("input_shapes")
            return SyntheticDataProvider(
                self.spec,
                {k: tuple(v) for k, v in shapes.items()},
                **block,
            )
        if provider == "manifest":
            from remcil.training.manifest_provider import ManifestDataProvider

            # Relative paths in a run plan resolve against the plan's own
            # directory, the same way `protocol` does, so a plan stays portable
            # between the repository and a run directory.
            def _resolve(value):
                candidate = Path(value)
                if candidate.is_absolute() or self.base_dir is None:
                    return candidate
                return (Path(self.base_dir) / candidate).resolve()

            manifest_dir = _resolve(block.pop("manifest_dir"))
            roots = {
                name: _resolve(path) for name, path in dict(block.pop("roots")).items()
            }
            intercepts = block.pop("hu_intercepts", None)
            cache_dir = block.pop("volume_cache_dir", None)
            image_cache_dir = block.pop("image_cache_dir", None)
            return ManifestDataProvider(
                self.spec,
                manifest_dir,
                roots,
                hu_intercepts=None if intercepts is None else _resolve(intercepts),
                volume_cache_dir=None if cache_dir is None else _resolve(cache_dir),
                image_cache_dir=None if image_cache_dir is None else _resolve(image_cache_dir),
                **block,
            )
        raise RunnerError(
            f"unsupported data provider {provider!r}; expected 'synthetic' or "
            "'manifest'"
        )

    def build_runner(self, method: Optional[MethodAdapter] = None) -> ContinualRunner:
        return ContinualRunner(
            self.spec,
            self.config,
            self.build_provider(),
            method,
            protocol_path=self.protocol_path,
            data_config=self.data,
        )
