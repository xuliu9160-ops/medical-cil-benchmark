"""Patient-level stratified assignment of units to stages or splits (WP-4).

Everything here obeys brief §3 law 3: **the unit of assignment is the patient**,
never the image, study, scan or reconstruction. A patient contributes 3.49
studies in MIMIC-CXR and 2.36 reconstructions in CT-RATE, so assigning anything
finer than a patient leaks the patient across the boundary.

The algorithm is **iterative stratification** for multi-label data (Sechidis,
Tsoumakas & Vlahavas, ECML PKDD 2011), applied to patients rather than to
examples. scikit-learn's :class:`StratifiedGroupKFold` is the closest thing in
common use and is the right analogy to cite, but it stratifies a **single**
label while respecting groups; we need many labels stratified *and* groups
respected at once, and no library primitive does both. That combination is our
adaptation and is graded E4 in ``docs/DESIGN_DECISIONS.md`` (D-B2) accordingly.

**What is balanced, and why it is positive counts rather than patient counts.**
The protocol's admission thresholds are stated in positive *samples* -- brief
§WP-5 requires ≥200 positives per class in each stage's train pool. Balancing
patient counts does not control that, because patients contribute wildly
different numbers of positive studies. So the primary objective here is the
per-label **positive-sample** count, with patient count as the secondary
objective in the tie-break. Both are reported; neither is assumed.

**Determinism.** Identical input and identical seed give a byte-identical
assignment. The seeded permutation exists only so that the assignment does not
inherit an artefact of the order patient identifiers happen to sort in; every
comparison after it is a deterministic total order. There is no call into the
global RNG (the F-6 lesson), and no dependence on set or dict iteration order.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Mapping, Sequence, Tuple


class SplittingError(ValueError):
    """Raised when a stratification request is not answerable as stated."""


#: Fold sentinel for patients drawn out of an official train split into dev by
#: the WP-5 revision. It is written into the restricted assignment table so the
#: manifest builder can recognise them without re-running the draw; two
#: independent readers of one string beats two independent draws.
DEV_AUGMENTED_FOLD = "dev_augmented"


@dataclass(frozen=True)
class FoldSpec:
    """One target fold: its name and the share of units it should receive."""

    name: str
    proportion: float


@dataclass(frozen=True)
class StratificationReport:
    """What the assignment achieved, in the terms the thresholds are stated in."""

    fold_of_unit: Mapping[str, str]
    units_per_fold: Mapping[str, int]
    label_weight_per_fold: Mapping[str, Mapping[str, float]]
    target_units_per_fold: Mapping[str, float]
    target_label_weight_per_fold: Mapping[str, Mapping[str, float]]
    seed: int

    def worst_label_relative_error(self) -> Tuple[str, str, float]:
        """The (fold, label, relative error) furthest from its target.

        Reported rather than asserted: a rare label in a small fold can miss its
        target by a wide relative margin while still clearing the absolute
        threshold that actually matters. The absolute check belongs to WP-5.
        """
        worst = ("", "", 0.0)
        for fold, per_label in self.label_weight_per_fold.items():
            for label, achieved in per_label.items():
                target = self.target_label_weight_per_fold[fold][label]
                if target <= 0:
                    continue
                error = abs(achieved - target) / target
                if error > worst[2]:
                    worst = (fold, label, error)
        return worst


def iterative_stratification(
    unit_ids: Sequence[str],
    label_names: Sequence[str],
    label_weights: Sequence[Sequence[float]],
    folds: Sequence[FoldSpec],
    seed: int,
) -> StratificationReport:
    """Assign each unit to exactly one fold, balancing every label at once.

    ``label_weights[i][j]`` is unit ``i``'s contribution to label ``j`` -- here,
    the number of that patient's samples that are positive for that class. Zero
    is meaningful and common: most patients are negative for most classes.

    The outer loop always takes the label with the **least** remaining weight.
    That ordering is the whole trick: the scarcest class is placed while there is
    still freedom to place it well, instead of being left to whatever folds
    happen to have room at the end. It is why this beats independent per-label
    stratification on rare classes, which is the regime our thresholds live in.
    """
    if not unit_ids:
        raise SplittingError("no units to assign")
    if len(label_weights) != len(unit_ids):
        raise SplittingError(
            f"{len(label_weights)} weight rows for {len(unit_ids)} units"
        )
    n_labels = len(label_names)
    for row in label_weights:
        if len(row) != n_labels:
            raise SplittingError(f"weight row has {len(row)} entries, want {n_labels}")
        if any(value < 0 for value in row):
            raise SplittingError("label weights must be non-negative")
    if not folds:
        raise SplittingError("no folds to assign into")
    total_proportion = sum(fold.proportion for fold in folds)
    if abs(total_proportion - 1.0) > 1e-9:
        raise SplittingError(f"fold proportions sum to {total_proportion}, want 1.0")
    if len(set(fold.name for fold in folds)) != len(folds):
        raise SplittingError("fold names must be unique")
    if len(set(unit_ids)) != len(unit_ids):
        raise SplittingError("unit ids must be unique")

    n_units = len(unit_ids)
    n_folds = len(folds)

    # Desired remaining capacity, decremented as units land. These go negative
    # for over-filled folds, which is correct: a negative desire makes a fold
    # the least attractive target, which is how the algorithm self-corrects.
    want_units: List[float] = [fold.proportion * n_units for fold in folds]
    label_total = [
        sum(label_weights[i][j] for i in range(n_units)) for j in range(n_labels)
    ]
    want_label: List[List[float]] = [
        [fold.proportion * label_total[j] for j in range(n_labels)] for fold in folds
    ]
    target_units = {folds[m].name: want_units[m] for m in range(n_folds)}
    target_label = {
        folds[m].name: {label_names[j]: want_label[m][j] for j in range(n_labels)}
        for m in range(n_folds)
    }

    order = list(range(n_units))
    random.Random(seed).shuffle(order)

    unassigned = [True] * n_units
    remaining_label = list(label_total)
    assignment: Dict[str, str] = {}
    achieved_units = [0] * n_folds
    achieved_label = [[0.0] * n_labels for _ in range(n_folds)]

    def place(unit: int, fold: int) -> None:
        assignment[str(unit_ids[unit])] = folds[fold].name
        unassigned[unit] = False
        achieved_units[fold] += 1
        want_units[fold] -= 1
        for j in range(n_labels):
            weight = label_weights[unit][j]
            if weight:
                achieved_label[fold][j] += weight
                want_label[fold][j] -= weight
                remaining_label[j] -= weight

    n_left = n_units
    while n_left:
        # The scarcest label that any unassigned unit still carries.
        scarcest = -1
        scarcest_weight = 0.0
        for j in range(n_labels):
            if remaining_label[j] > 0 and (
                scarcest < 0 or remaining_label[j] < scarcest_weight
            ):
                scarcest, scarcest_weight = j, remaining_label[j]

        if scarcest < 0:
            # Only all-negative units are left. Fill by remaining unit capacity.
            for unit in order:
                if not unassigned[unit]:
                    continue
                fold = max(range(n_folds), key=lambda m: (want_units[m], -m))
                place(unit, fold)
                n_left -= 1
            break

        for unit in order:
            if not unassigned[unit] or label_weights[unit][scarcest] <= 0:
                continue
            fold = max(
                range(n_folds),
                key=lambda m: (want_label[m][scarcest], want_units[m], -m),
            )
            place(unit, fold)
            n_left -= 1

    return StratificationReport(
        fold_of_unit=assignment,
        units_per_fold={folds[m].name: achieved_units[m] for m in range(n_folds)},
        label_weight_per_fold={
            folds[m].name: {
                label_names[j]: achieved_label[m][j] for j in range(n_labels)
            }
            for m in range(n_folds)
        },
        target_units_per_fold=target_units,
        target_label_weight_per_fold=target_label,
        seed=seed,
    )


@dataclass(frozen=True)
class ThresholdDraw:
    """The result of :func:`draw_until_threshold`."""

    #: units taken, in draw order (not sorted -- the order is the evidence)
    units: Tuple[str, ...]
    #: label totals of the combined cohort once the draw stopped
    totals: Dict[str, float]
    #: label totals the cohort started from, before any unit was taken
    initial_totals: Dict[str, float]
    seed: int
    target: float

    @property
    def count(self) -> int:
        return len(self.units)


def draw_until_threshold(
    units: Sequence[str],
    label_names: Sequence[str],
    weights: Sequence[Sequence[float]],
    target: float,
    seed: int,
    initial: Mapping[str, float] | None = None,
) -> ThresholdDraw:
    """Take units in one seeded random order until every label clears ``target``.

    Used to grow an evaluation cohort that a threshold check has found too thin.
    Three properties make it usable for that, and each is a constraint rather
    than a convenience:

    * **Label-blind.** A unit enters because it is next in the permutation, never
      because of what its labels say. Drawing on label value would clear the
      counts while pulling the cohort's prevalence away from the cohort it is
      supposed to be comparable with -- which is a worse defect than the thinness
      it repairs, and a silent one.
    * **Stopping is on the combined total.** ``initial`` carries what the cohort
      already holds, so the draw stops when the *cohort* clears the bar, not when
      the drawn units alone do. Getting this wrong overshoots: measured on the
      2D dev cohort, ignoring 1,733 studies already present asked for 789
      patients where 566 suffice.
    * **The size is a consequence, not a parameter.** The caller sets the bar;
      how many units that costs is measured, never chosen.

    Raises :class:`SplittingError` if the units run out before the bar is met --
    the remedy is unavailable, and that must stop a build rather than return a
    cohort that quietly does not clear.
    """
    if len(units) != len(weights):
        raise SplittingError(
            f"{len(units)} units but {len(weights)} weight rows; they must match"
        )
    running = {name: 0.0 for name in label_names}
    if initial is not None:
        unknown = set(initial) - set(label_names)
        if unknown:
            raise SplittingError(
                f"initial totals name labels that are not being drawn on: "
                f"{sorted(unknown)}"
            )
        running.update({name: float(initial.get(name, 0.0)) for name in label_names})
    start = dict(running)

    def clears() -> bool:
        return all(running[name] >= target for name in label_names)

    order = list(range(len(units)))
    random.Random(seed).shuffle(order)
    taken: List[str] = []
    for position in order:
        if clears():
            break
        taken.append(units[position])
        for column, name in enumerate(label_names):
            running[name] += float(weights[position][column])
    if not clears():
        short = sorted(name for name in label_names if running[name] < target)
        raise SplittingError(
            f"the draw consumed all {len(units)} units without reaching "
            f"{target} on {short}; the cohort cannot be repaired this way"
        )
    return ThresholdDraw(
        units=tuple(taken),
        totals=running,
        initial_totals=start,
        seed=seed,
        target=float(target),
    )
