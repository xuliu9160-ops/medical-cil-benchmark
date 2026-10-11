"""Patient-level bootstrap confidence intervals (section 9.3).

The resampling unit is the **patient**, never the image and never the CT
reconstruction.  This is not a detail: a MIMIC-CXR patient contributes 3.49
studies on average and a CT-RATE patient 2.36 reconstructions, so resampling
images or reconstructions would treat correlated observations as independent and
report an interval narrower than the data supports.

Method: the non-parametric percentile bootstrap.  Patients are drawn with
replacement to the original patient count; every sample belonging to a drawn
patient is included, as many times as that patient was drawn; the statistic is
recomputed on the resampled index set.

Two properties worth being explicit about:

* **A replicate can be undefined.**  A resample can easily contain no positive
  for a rare class, which makes AP or AUROC undefined for that replicate.  Such a
  replicate is *excluded* from the percentiles and counted, never coerced to 0.0
  (section 9.3: undefined is recorded as undefined).  The count is returned so a
  suspiciously thin interval can be recognised as such.
* **No global RNG is touched.**  A dedicated ``torch.Generator`` is seeded from
  the caller's seed, so calling this never perturbs training or model
  initialisation reproducibility (the F-6 lesson).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import torch


class BootstrapError(ValueError):
    """The bootstrap was asked for something it cannot deliver."""


@dataclass(frozen=True)
class BootstrapCI:
    """A percentile bootstrap interval and the bookkeeping behind it."""

    point_estimate: Optional[float]
    lower: Optional[float]
    upper: Optional[float]
    level: float
    n_resamples: int
    n_patients: int
    n_defined_resamples: int
    n_undefined_resamples: int
    seed: int

    @property
    def defined(self) -> bool:
        return self.lower is not None and self.upper is not None


def group_indices_by_patient(
    patient_ids: Sequence,
) -> Tuple[Tuple, Tuple[Tuple[int, ...], ...]]:
    """Map a per-sample patient id column to per-patient index tuples.

    Returns ``(patients, groups)`` with ``patients`` in first-appearance order and
    ``groups[i]`` the sample indices of ``patients[i]``.  First-appearance order
    rather than sorted order so the function never has to compare ids of mixed
    type; the bootstrap's own draw is seeded, so order does not affect the result
    given a fixed seed and a fixed input.
    """
    order: List = []
    groups: Dict[object, List[int]] = {}
    for index, pid in enumerate(patient_ids):
        if pid not in groups:
            groups[pid] = []
            order.append(pid)
        groups[pid].append(index)
    return tuple(order), tuple(tuple(groups[p]) for p in order)


def _percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile on an already-sorted sequence.

    Written out rather than delegated so the interpolation convention is fixed in
    this repository and cannot change under us with a library upgrade.
    """
    n = len(values)
    if n == 1:
        return float(values[0])
    position = q * (n - 1)
    low = int(position)
    high = min(low + 1, n - 1)
    frac = position - low
    return float(values[low] * (1.0 - frac) + values[high] * frac)


def patient_bootstrap_ci(
    patient_ids: Sequence,
    statistic: Callable[[Tuple[int, ...]], Optional[float]],
    *,
    n_resamples: int = 1000,
    level: float = 0.95,
    seed: int = 2027,
) -> BootstrapCI:
    """Percentile bootstrap CI for ``statistic``, resampling **patients**.

    ``patient_ids`` is one patient identifier per *sample*, aligned with the rows
    the statistic indexes.  ``statistic`` receives a tuple of sample indices (with
    repeats, in patient-draw order) and returns the metric, or ``None`` when the
    metric is undefined on that resample.

    The point estimate is ``statistic`` on the full, unresampled index set.
    """
    if not 0.0 < level < 1.0:
        raise BootstrapError(f"level must be in (0, 1), got {level}")
    if n_resamples < 1:
        raise BootstrapError(f"n_resamples must be >= 1, got {n_resamples}")

    patients, groups = group_indices_by_patient(patient_ids)
    n_patients = len(patients)
    if n_patients == 0:
        raise BootstrapError("no patients to resample")

    point = statistic(tuple(range(len(patient_ids))))

    generator = torch.Generator()
    generator.manual_seed(int(seed))

    replicates: List[float] = []
    n_undefined = 0
    for _ in range(n_resamples):
        draw = torch.randint(
            low=0, high=n_patients, size=(n_patients,), generator=generator
        )
        indices: List[int] = []
        for patient_position in draw.tolist():
            indices.extend(groups[patient_position])
        value = statistic(tuple(indices))
        if value is None:
            n_undefined += 1
        else:
            replicates.append(float(value))

    if not replicates:
        return BootstrapCI(
            point_estimate=point,
            lower=None,
            upper=None,
            level=level,
            n_resamples=n_resamples,
            n_patients=n_patients,
            n_defined_resamples=0,
            n_undefined_resamples=n_undefined,
            seed=int(seed),
        )

    replicates.sort()
    alpha = (1.0 - level) / 2.0
    return BootstrapCI(
        point_estimate=point,
        lower=_percentile(replicates, alpha),
        upper=_percentile(replicates, 1.0 - alpha),
        level=level,
        n_resamples=n_resamples,
        n_patients=n_patients,
        n_defined_resamples=len(replicates),
        n_undefined_resamples=n_undefined,
        seed=int(seed),
    )
