"""Deterministic synthetic sources for validating the public training pipeline.

This is a *synthetic* data layer used only to exercise the protocol, batch,
device and training contracts. It does not model any real medical distribution
and never references real datasets or diseases.

Samples are generated deterministically from ``(synthetic_data_seed,
sample_index)`` via local ``torch.Generator`` instances, so sample *content* is
independent of access order, shuffle order, and the global torch RNG.

Seed contract
-------------

* ``synthetic_data_seed`` controls a sample's tensor + annotation *content*.
* ``data_order_seed`` (see :func:`build_source_loader`) controls the *order* in
  which samples are visited.

The two are distinct. Sample content must not depend on ``data_order_seed`` or
on global RNG history.

Mixed steps
-----------

:class:`MixedStageLoader` realizes the protocol's ``source_sampling`` policy:
one epoch is exactly one pass over the ``anchor_source``, and every anchor
micro-batch is paired with one micro-batch drawn by a deterministic cycling pass
over each companion source. The companion pass restarts as often as needed; its
order comes only from its own ``data_order_seed``, never from the global RNG.
"""

from __future__ import annotations

from typing import Any, Dict, Iterator, List, Mapping, Sequence, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

from remcil.data.batch import (
    LEGAL_SPLITS,
    TRAIN_SPLIT,
    BatchContractError,
    MixedStageBatch,
    SourceBatch,
    collate_source_batch,
)
from remcil.data.labels import encode_evaluation_labels, encode_sample_labels
from remcil.protocol import ProtocolSpec, SourceSpec, StageSpec

SUPERVISION_SCOPE = "supervision"
EVALUATION_SCOPE = "evaluation"
LEGAL_SCOPES = frozenset({SUPERVISION_SCOPE, EVALUATION_SCOPE})

_SEED_STRIDE = 1_000_003


def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive int, got {value!r}")
    return value


def _non_negative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a non-negative int, got {value!r}")
    return value


class SyntheticSourceDataset(Dataset):
    """Deterministic synthetic samples for one ``(stage, source, split)`` triple.

    The sample's supervision scope is exactly
    ``spec.supervised_classes(source_stage, source)``: observations are drawn
    only for those classes, so every other global position stays masked. This
    mirrors a real mixed-dimensional source, where a native-2D dataset has
    annotation authority over only a subset of a stage's new classes.

    ``samples_per_patient`` lets a test build a cohort with realistic
    patient-level grouping, so patient-level leakage checks have something to
    check.

    ``label_positive_rate`` is the per-class probability of a positive
    observation; ``label_missing_rate`` is the probability that an in-scope
    class is simply not observed (encoded as ``None`` -> masked). Setting
    ``label_missing_rate = 1.0`` produces a fully degenerate source, which is
    how the zero-valid-label path is tested.

    ``scope`` selects the label semantics:

    * ``"supervision"`` (default) -- the training scope
      ``spec.supervised_classes(stage, source)``;
    * ``"evaluation"`` -- the held-out-test scope
      ``spec.evaluation_class_indices(stage, source)``, i.e. every class this
      source annotates that has already been introduced. A test set must carry
      old labels, which is exactly what training must not.
    """

    def __init__(
        self,
        spec: ProtocolSpec,
        source_stage: Union[str, int, StageSpec],
        source: Union[str, SourceSpec],
        input_shape: Tuple[int, ...],
        num_samples: int,
        synthetic_data_seed: int,
        *,
        split: str = TRAIN_SPLIT,
        scope: str = "supervision",
        samples_per_patient: int = 1,
        label_positive_rate: float = 0.5,
        label_missing_rate: float = 0.0,
    ):
        super().__init__()
        if not isinstance(spec, ProtocolSpec):
            raise TypeError("spec must be a ProtocolSpec")
        source_spec = spec.get_source(source)
        stage_spec = spec.get_stage(source_stage)

        _positive_int(num_samples, "num_samples")
        _non_negative_int(synthetic_data_seed, "synthetic_data_seed")
        _positive_int(samples_per_patient, "samples_per_patient")
        if split not in LEGAL_SPLITS:
            raise ValueError(f"illegal split {split!r}; legal: {sorted(LEGAL_SPLITS)}")
        if scope not in LEGAL_SCOPES:
            raise ValueError(f"illegal scope {scope!r}; legal: {sorted(LEGAL_SCOPES)}")
        for rate, name in (
            (label_positive_rate, "label_positive_rate"),
            (label_missing_rate, "label_missing_rate"),
        ):
            if not (0.0 <= float(rate) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {rate!r}")

        shape = tuple(input_shape)
        if any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape):
            raise ValueError(f"input_shape dims must be positive ints, got {shape}")
        if len(shape) + 1 != source_spec.tensor_rank:
            raise ValueError(
                f"source {source_spec.name!r} declares tensor_rank "
                f"{source_spec.tensor_rank} (collated batch rank), so a per-sample "
                f"input_shape must have {source_spec.tensor_rank - 1} dims, "
                f"got {shape}"
            )

        self.spec = spec
        self.stage = stage_spec
        self.source = source_spec
        self.input_shape = shape
        self.num_samples = num_samples
        self.synthetic_data_seed = synthetic_data_seed
        self.split = split
        self.scope = scope
        self.samples_per_patient = samples_per_patient
        self.label_positive_rate = float(label_positive_rate)
        self.label_missing_rate = float(label_missing_rate)
        if scope == SUPERVISION_SCOPE:
            self._scope_classes = spec.supervised_classes(stage_spec, source_spec)
        else:
            self._scope_classes = tuple(
                spec.global_classes[i]
                for i in spec.evaluation_class_indices(stage_spec, source_spec)
            )
        if len(self._scope_classes) == 0:
            raise ValueError(
                f"source {source_spec.name!r} has an empty {scope} scope at stage "
                f"{stage_spec.name!r}"
            )

    # -- identity ---------------------------------------------------------
    @property
    def ndim(self) -> int:
        """Per-sample input tensor rank (collated rank minus the batch dim)."""
        return len(self.input_shape)

    @property
    def prefix(self) -> str:
        return f"{self.source.name}:{self.stage.name}:{self.split}"

    def sample_id(self, index: int) -> str:
        return f"{self.prefix}:s{index:06d}"

    def patient_id(self, index: int) -> str:
        return f"{self.prefix}:p{index // self.samples_per_patient:06d}"

    def study_id(self, index: int) -> str:
        return f"{self.prefix}:t{index:06d}"

    # -- generation -------------------------------------------------------
    def _sample_seed(self, index: int, component: int) -> int:
        return self.synthetic_data_seed * _SEED_STRIDE + index * 3 + component

    def _make_x(self, index: int) -> torch.Tensor:
        generator = torch.Generator()
        generator.manual_seed(self._sample_seed(index, 0))
        return torch.randn(*self.input_shape, generator=generator)

    def _make_observations(self, index: int) -> Dict[str, Any]:
        generator = torch.Generator()
        generator.manual_seed(self._sample_seed(index, 1))
        observations: Dict[str, Any] = {}
        for class_name in self._scope_classes:
            draws = torch.rand(2, generator=generator)
            if float(draws[0]) < self.label_missing_rate:
                observations[class_name] = None
            else:
                observations[class_name] = int(
                    float(draws[1]) < self.label_positive_rate
                )
        return observations

    # -- Dataset protocol -------------------------------------------------
    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if index < 0:
            index += self.num_samples
        if index < 0 or index >= self.num_samples:
            raise IndexError(
                f"index {index} out of range for dataset of size {self.num_samples}"
            )
        observations = self._make_observations(index)
        if self.scope == SUPERVISION_SCOPE:
            encoded = encode_sample_labels(
                self.spec, self.stage, self.source, observations
            )
        else:
            encoded = encode_evaluation_labels(
                self.spec, self.stage, self.source, observations
            )
        return {
            "x": self._make_x(index),
            "target": encoded.target,
            "valid_label_mask": encoded.valid_label_mask,
            "sample_id": self.sample_id(index),
            "patient_id": self.patient_id(index),
            "study_id": self.study_id(index),
            "source": self.source.name,
            "source_stage": self.stage.name,
            "split": self.split,
        }


# ---------------------------------------------------------------------------
# Loaders
# ---------------------------------------------------------------------------
_EPOCH_SEED_STRIDE = 7_919


def epoch_order_seed(base_data_order_seed: int, epoch: int) -> int:
    """Deterministic per-epoch data-order seed.

    A loader is rebuilt at the start of every epoch with
    ``epoch_order_seed(base, epoch)``, so an epoch's visiting order is a pure
    function of ``(base_data_order_seed, epoch)`` rather than of how many times
    a long-lived generator happened to be advanced.

    That is what makes resume correct: a run resumed at an epoch boundary
    reconstructs exactly the same order for every remaining epoch, without
    having to checkpoint a DataLoader iterator.
    """
    _non_negative_int(base_data_order_seed, "base_data_order_seed")
    _non_negative_int(epoch, "epoch")
    return base_data_order_seed * _EPOCH_SEED_STRIDE + epoch


def source_order_seed(epoch_seed: int, source_index: int, num_sources: int) -> int:
    """Distinct per-source order seeds derived from one epoch seed.

    Two sources given the same seed draw the *same* permutation, so with equal
    sample counts the 2D and 3D streams are paired identically every epoch --
    the pairing stops being independent, which is not what a mixed-dimensional
    step is supposed to sample.

    ``epoch_seed * num_sources + source_index`` is injective for
    ``source_index < num_sources``, so no two (epoch, source) pairs ever collide.
    """
    _non_negative_int(epoch_seed, "epoch_seed")
    _non_negative_int(source_index, "source_index")
    _positive_int(num_sources, "num_sources")
    if source_index >= num_sources:
        raise ValueError(
            f"source_index {source_index} is not below num_sources {num_sources}"
        )
    return epoch_seed * num_sources + source_index


def build_source_loader(
    dataset: Dataset,
    batch_size: int,
    shuffle: bool = True,
    data_order_seed: int = 0,
    num_workers: int = 0,
    drop_last: bool = False,
    **dataloader_kwargs,
) -> DataLoader:
    """Build a deterministic single-source DataLoader yielding SourceBatches.

    An independent ``torch.Generator`` seeded with ``data_order_seed`` is always
    supplied, so the sample order depends only on ``data_order_seed`` -- never on
    the global torch RNG. This matters even when ``shuffle`` is false: a
    ``DataLoader`` with no generator draws its base seed from the global RNG on
    every iteration, so an unshuffled loader would still perturb the global
    stream. Defaults to ``num_workers=0`` for deterministic single-process
    behavior.
    """
    _positive_int(batch_size, "batch_size")
    _non_negative_int(data_order_seed, "data_order_seed")

    # A generator is supplied even when ``shuffle`` is false. PyTorch's
    # DataLoader draws a base seed from the *global* RNG whenever
    # ``generator is None`` -- so an unshuffled loader would still perturb the
    # global stream every time it was iterated, which is exactly what an
    # end-of-stage estimation sweep must not do.
    generator = torch.Generator()
    generator.manual_seed(data_order_seed)

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        num_workers=num_workers,
        drop_last=drop_last,
        collate_fn=collate_source_batch,
        **dataloader_kwargs,
    )


def epoch_batch_sizes(pool_size: int, batch_size: int, drop_last: bool) -> List[int]:
    """The batch sizes one pass over a pool actually yields, short tail included."""
    if batch_size <= 0:
        return []
    full, remainder = divmod(pool_size, batch_size)
    sizes = [batch_size] * full
    if remainder and not drop_last:
        sizes.append(remainder)
    return sizes


def samples_drawn(sizes: Sequence[int], steps: int) -> int:
    """Samples yielded by a cyclic iterator over ``sizes`` in ``steps`` batches.

    A companion source is restarted whenever it runs out, so an epoch takes a
    whole number of *batches* from it and not a whole number of *passes*. The
    remainder therefore lands wherever the anchor's step count leaves it.
    """
    if not sizes:
        return 0
    cycles, remainder = divmod(steps, len(sizes))
    return cycles * sum(sizes) + sum(sizes[:remainder])


class MixedStageLoader:
    """Yields one :class:`MixedStageBatch` per logical training step.

    One epoch is exactly one pass over the protocol's ``anchor_source``. Each
    anchor micro-batch is paired with one micro-batch from every companion
    source, drawn by a deterministic cycling pass (``companion_policy =
    "deterministic_cycle"``): when a companion loader is exhausted it is simply
    restarted, so a smaller companion source is covered repeatedly and a larger
    one is covered partially, always in an order fixed by its own
    ``data_order_seed``.

    **A trap that anyone tuning this will walk into.** The number of steps in an
    epoch is set by the anchor alone, so the number of companion samples drawn
    per epoch is ``len(self) * batch_size[companion]`` -- it has nothing to do
    with how large the companion pool is. Two consequences follow, and neither
    is visible in the name of any parameter:

    * A companion pool a fifth the size is not trained for a fifth as long; it
      is trained for the same number of steps with each image seen five times as
      often. In MD-MCIL that is exactly T2: 5,814 images against 30,244, each
      seen ~50 times against ~9.6 (freeze report §27, risk 15).
    * **Raising ``batch_size[anchor]`` silently lowers companion exposure.** It
      shortens the epoch, so at ``b_3D = 16`` every 2D image is seen half as
      often as at 8 while nothing in the configuration says the 2D stream
      changed. Anyone who raises the 3D batch to fit the GPU better has, without
      being told, halved 2D training.

    :meth:`effective_passes` computes both from the loaders rather than leaving
    them to be derived, because the derivation is the part that goes wrong.
    """

    def __init__(self, spec: ProtocolSpec, loaders: Mapping[str, DataLoader]):
        if not isinstance(spec, ProtocolSpec):
            raise TypeError("spec must be a ProtocolSpec")
        missing = set(spec.source_names) - set(loaders)
        if missing:
            raise BatchContractError(
                f"MixedStageLoader is missing loader(s) for {sorted(missing)}"
            )
        extra = set(loaders) - set(spec.source_names)
        if extra:
            raise BatchContractError(
                f"MixedStageLoader has undeclared loader(s) {sorted(extra)}"
            )
        policy = spec.source_sampling
        if policy.companion_policy != "deterministic_cycle":
            raise BatchContractError(
                f"unsupported companion_policy {policy.companion_policy!r}"
            )
        self.spec = spec
        self.loaders = dict(loaders)
        self.anchor_source = policy.anchor_source
        anchor_loader = self.loaders[self.anchor_source]
        if len(anchor_loader) == 0:
            raise BatchContractError("the anchor loader yields no batches")

    def __len__(self) -> int:
        return len(self.loaders[self.anchor_source])

    def effective_passes(self) -> Dict[str, float]:
        """Passes over each source's own pool in one epoch, counted not assumed.

        Freeze report §27 requires this per source in every stage report rather
        than left to the reader: at T2 it is ~5 for `native_2d` against ~1 at
        T0, and a reader told only "ten epochs a stage" would assume 10 and 10.

        The count is exact, and the exactness is not pedantry. ``steps × batch``
        over-counts a companion, because the companion's own last batch of each
        cycle is short when ``drop_last`` is false, and at T2 the companion
        cycles five times inside one epoch. Getting this right is the same
        discipline that produced the number in the first place: ask the loaders,
        do not multiply.
        """
        steps = len(self)
        passes: Dict[str, float] = {}
        for name, loader in self.loaders.items():
            size = len(loader.dataset)  # type: ignore[arg-type]
            sizes = epoch_batch_sizes(
                size, int(loader.batch_size or 0), bool(loader.drop_last)
            )
            passes[name] = samples_drawn(sizes, steps) / size if size else float("nan")
        return passes

    @property
    def companion_sources(self) -> Tuple[str, ...]:
        return tuple(
            name for name in self.spec.source_names if name != self.anchor_source
        )

    def __iter__(self) -> Iterator[MixedStageBatch]:
        companions: Dict[str, Iterator[SourceBatch]] = {
            name: iter(self.loaders[name]) for name in self.companion_sources
        }
        for anchor_batch in self.loaders[self.anchor_source]:
            batches: Dict[str, SourceBatch] = {self.anchor_source: anchor_batch}
            for name in self.companion_sources:
                try:
                    batches[name] = next(companions[name])
                except StopIteration:
                    companions[name] = iter(self.loaders[name])
                    batches[name] = next(companions[name])
            yield MixedStageBatch.from_mapping(self.spec, batches)


def build_mixed_stage_loader(
    spec: ProtocolSpec,
    datasets: Mapping[str, Dataset],
    batch_size: Union[int, Mapping[str, int]],
    *,
    shuffle: bool = True,
    data_order_seed: Union[int, Mapping[str, int]] = 0,
    drop_last: bool = False,
) -> MixedStageLoader:
    """Convenience builder: one loader per source, then a MixedStageLoader.

    ``batch_size`` and ``data_order_seed`` may be a single value or a per-source
    mapping.

    **``batch_size[anchor]`` is not a throughput knob.** It sets the length of
    the epoch, and therefore how many companion samples are drawn in one --
    raising it halves companion exposure without changing any companion
    setting. See :class:`MixedStageLoader` and freeze report §27; check
    :meth:`MixedStageLoader.effective_passes` after changing it.

    A single ``data_order_seed`` is **derived** into a distinct seed per source
    (:func:`source_order_seed`) rather than copied. Copying it would give two
    equally sized sources the same permutation, so the 2D and 3D streams would
    be paired identically every epoch and the pairing would stop being
    independent. A caller who genuinely wants correlated orders can still say so
    by passing an explicit mapping.
    """

    def _per_source(value, name):
        if isinstance(value, Mapping):
            missing = set(spec.source_names) - set(value)
            if missing:
                raise ValueError(f"{name} is missing source(s) {sorted(missing)}")
            return {s: value[s] for s in spec.source_names}
        return {s: value for s in spec.source_names}

    sizes = _per_source(batch_size, "batch_size")
    if isinstance(data_order_seed, Mapping):
        seeds = _per_source(data_order_seed, "data_order_seed")
    else:
        seeds = {
            source: source_order_seed(data_order_seed, index, len(spec.source_names))
            for index, source in enumerate(spec.source_names)
        }
    loaders = {
        source: build_source_loader(
            datasets[source],
            batch_size=sizes[source],
            shuffle=shuffle,
            data_order_seed=seeds[source],
            drop_last=drop_last,
        )
        for source in spec.source_names
    }
    return MixedStageLoader(spec, loaders)
