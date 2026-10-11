"""Where a run gets its data.

The runner never constructs datasets itself. It asks a **data provider** for a
stage's training datasets and test loaders, so the same runner drives the
synthetic development protocol today and the frozen MIMIC-CXR-JPG / CT-RATE
manifests later, with no change to any method.

A provider must return one entry per declared protocol source: a missing source
would silently remove a dimension from either training or the
dimension-balanced metric.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional

from torch.utils.data import Dataset

from remcil.data.synthetic import SyntheticSourceDataset, build_source_loader
from remcil.protocol import ProtocolSpec


class DataProviderError(ValueError):
    """Raised when a provider does not satisfy the provider contract."""


class StageDataProvider:
    """Interface: per-stage training datasets and per-stage test loaders."""

    #: short identifier recorded in the run manifest
    name: str = "provider"

    def train_datasets(self, stage: str) -> Mapping[str, Dataset]:
        raise NotImplementedError

    def dev_loaders(self, stage: str) -> Optional[Mapping[str, Any]]:
        """A held-out cohort for choosing hyperparameters, or ``None``.

        Every method in this benchmark has at least one hyperparameter that must
        be tuned -- lambda, alpha, beta, the replay budget -- and tuning them on
        the test cohort would make the main table indefensible. A provider that
        returns ``None`` here is usable for development but cannot support a
        formal run (D-D12).
        """
        return None

    def eval_loaders(self, stage: str) -> Mapping[str, Any]:
        raise NotImplementedError

    def describe(self) -> Dict[str, Any]:
        """JSON-compatible provenance recorded in the run manifest."""
        return {"provider": self.name}


def check_sources(spec: ProtocolSpec, mapping: Mapping[str, Any], what: str) -> None:
    missing = set(spec.source_names) - set(mapping)
    if missing:
        raise DataProviderError(f"{what} is missing source(s) {sorted(missing)}")
    extra = set(mapping) - set(spec.source_names)
    if extra:
        raise DataProviderError(f"{what} has undeclared source(s) {sorted(extra)}")


class SyntheticDataProvider(StageDataProvider):
    """Deterministic synthetic data for every stage and source.

    ``train_samples`` / ``eval_samples`` may be an int (used for every source)
    or a per-source mapping, so a run can reproduce a realistic size imbalance
    between the native-2D and native-3D sources.
    """

    name = "synthetic"

    def __init__(
        self,
        spec: ProtocolSpec,
        input_shapes: Mapping[str, tuple],
        train_samples=8,
        eval_samples=16,
        train_seed: int = 0,
        eval_seed: int = 1000,
        dev_samples=None,
        dev_seed: int = 2000,
        eval_batch_size: int = 4,
        samples_per_patient: int = 1,
        label_positive_rate: float = 0.5,
        label_missing_rate: float = 0.0,
    ):
        check_sources(spec, input_shapes, "input_shapes")
        self.spec = spec
        self.input_shapes = dict(input_shapes)
        self.train_samples = self._per_source(spec, train_samples, "train_samples")
        self.eval_samples = self._per_source(spec, eval_samples, "eval_samples")
        # a dev cohort defaults to the same size as the test cohort; it is a
        # *separate* draw (its own seed) and a separate split, so nothing chosen
        # on it can have been chosen by looking at the test data
        self.dev_samples = self._per_source(
            spec, eval_samples if dev_samples is None else dev_samples, "dev_samples"
        )
        self.train_seed = train_seed
        self.eval_seed = eval_seed
        self.dev_seed = dev_seed
        self.eval_batch_size = eval_batch_size
        self.samples_per_patient = samples_per_patient
        self.label_positive_rate = label_positive_rate
        self.label_missing_rate = label_missing_rate

    @staticmethod
    def _per_source(spec: ProtocolSpec, value, what: str) -> Dict[str, int]:
        if isinstance(value, Mapping):
            check_sources(spec, value, what)
            return {s: int(value[s]) for s in spec.source_names}
        return {s: int(value) for s in spec.source_names}

    def _stage_seed(self, base: int, stage: str) -> int:
        return base + 101 * self.spec.stage_index(stage)

    def train_datasets(self, stage: str) -> Dict[str, Dataset]:
        return {
            source: SyntheticSourceDataset(
                self.spec,
                stage,
                source,
                self.input_shapes[source],
                self.train_samples[source],
                synthetic_data_seed=self._stage_seed(self.train_seed, stage),
                split="train",
                scope="supervision",
                samples_per_patient=self.samples_per_patient,
                label_positive_rate=self.label_positive_rate,
                label_missing_rate=self.label_missing_rate,
            )
            for source in self.spec.source_names
        }

    def dev_loaders(self, stage: str) -> Dict[str, Any]:
        """The dev cohort: same shape as the test cohort, different draw.

        Fixed across stages like the test cohort, so a metric change reflects
        the model rather than the data.
        """
        return self._evaluation_loaders(
            stage, split="dev", seed=self.dev_seed, sizes=self.dev_samples
        )

    def eval_loaders(self, stage: str) -> Dict[str, Any]:
        return self._evaluation_loaders(
            stage, split="test", seed=self.eval_seed, sizes=self.eval_samples
        )

    def _evaluation_loaders(self, stage, *, split, seed, sizes) -> Dict[str, Any]:
        loaders = {}
        for source in self.spec.source_names:
            dataset = SyntheticSourceDataset(
                self.spec,
                stage,
                source,
                self.input_shapes[source],
                sizes[source],
                # the cohort is fixed across stages: same seed for every stage,
                # so a metric change reflects the model, not the data
                synthetic_data_seed=seed,
                split=split,
                scope="evaluation",
                samples_per_patient=self.samples_per_patient,
                label_positive_rate=self.label_positive_rate,
            )
            loaders[source] = build_source_loader(
                dataset, batch_size=self.eval_batch_size, shuffle=False
            )
        return loaders

    def describe(self) -> Dict[str, Any]:
        return {
            "provider": self.name,
            "train_samples": dict(self.train_samples),
            "eval_samples": dict(self.eval_samples),
            "dev_samples": dict(self.dev_samples),
            "dev_seed": self.dev_seed,
            "train_seed": self.train_seed,
            "eval_seed": self.eval_seed,
            "eval_batch_size": self.eval_batch_size,
            "samples_per_patient": self.samples_per_patient,
            "label_positive_rate": self.label_positive_rate,
            "label_missing_rate": self.label_missing_rate,
            "input_shapes": {k: list(v) for k, v in self.input_shapes.items()},
        }
