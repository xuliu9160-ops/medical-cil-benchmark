"""Patient-leakage detection over cohorts (brief §3 law 3, §5 stop condition).

Two rules this module exists to enforce, both of which are stop conditions
rather than warnings:

* **No patient may appear in two cohorts that must be disjoint** -- train and
  dev, train and test, dev and test, and any two stages of the same source.
* **A patient's samples may not be split across such a boundary**, which is the
  same rule stated at sample level and is the one a naive per-sample split
  breaks. A MIMIC-CXR patient contributes 3.49 studies and a CT-RATE patient
  2.36 reconstructions, so a sample-level split leaks by construction.

**Reports carry counts, never identifiers.** Brief §11 forbids restricted
identifiers -- ``subject_id``, ``study_id``, ``dicom_id``, ``patient_id``,
``scan_id`` -- from anything returned to the user, and an exception message is
exactly the kind of text that ends up pasted into a report. So the failure path
reports how many patients overlapped and between which cohorts, plus a stable
digest of the offending set so two runs can be compared, and never the ids
themselves. The ids remain available on disk for whoever is debugging.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Sequence, Tuple


class LeakageError(AssertionError):
    """Raised when two cohorts that must be disjoint share a patient."""


@dataclass(frozen=True)
class Overlap:
    """One violated disjointness constraint."""

    left: str
    right: str
    n_patients: int
    digest: str

    def describe(self) -> str:
        return (
            f"{self.left} and {self.right} share {self.n_patients} patient(s) "
            f"[set digest {self.digest[:12]}]"
        )


@dataclass(frozen=True)
class LeakageReport:
    """The outcome of one disjointness sweep. Safe to serialise and to show."""

    cohort_sizes: Mapping[str, int]
    pairs_checked: int
    overlaps: Sequence[Overlap]

    @property
    def clean(self) -> bool:
        return not self.overlaps

    def to_dict(self) -> dict:
        return {
            "cohort_patient_counts": dict(self.cohort_sizes),
            "pairs_checked": self.pairs_checked,
            "clean": self.clean,
            "overlaps": [
                {
                    "left": item.left,
                    "right": item.right,
                    "n_patients": item.n_patients,
                    "patient_set_sha256": item.digest,
                }
                for item in self.overlaps
            ],
        }


def _digest(patients: Iterable[str]) -> str:
    """A stable fingerprint of a patient set that reveals no patient.

    Sorted before hashing so the digest depends on the set, not on iteration
    order -- otherwise two runs finding the same leak would report different
    digests and look like different bugs.
    """
    joined = "\n".join(sorted(str(patient) for patient in patients))
    return hashlib.sha256(joined.encode()).hexdigest()


def check_patient_disjointness(
    cohorts: Mapping[str, Iterable[str]],
    must_be_disjoint: Sequence[Tuple[str, str]] | None = None,
) -> LeakageReport:
    """Check that the named cohort pairs share no patient.

    ``must_be_disjoint`` defaults to **every** pair, which is the right default:
    forgetting to list a pair is how a leak survives a check, so the caller has
    to opt *out* of a constraint rather than opt in. Pass an explicit list only
    where two cohorts are legitimately the same patients -- for instance the
    three per-stage dev manifests, which by DM-008 §7 hold identical rows.
    """
    sets: Dict[str, set] = {
        name: {str(patient) for patient in members} for name, members in cohorts.items()
    }
    names = sorted(sets)
    if must_be_disjoint is None:
        pairs = [
            (left, right)
            for index, left in enumerate(names)
            for right in names[index + 1 :]
        ]
    else:
        pairs = []
        for left, right in must_be_disjoint:
            for name in (left, right):
                if name not in sets:
                    raise KeyError(f"no cohort named {name!r}")
            pairs.append((left, right))

    overlaps: List[Overlap] = []
    for left, right in pairs:
        shared = sets[left] & sets[right]
        if shared:
            overlaps.append(
                Overlap(
                    left=left,
                    right=right,
                    n_patients=len(shared),
                    digest=_digest(shared),
                )
            )
    return LeakageReport(
        cohort_sizes={name: len(members) for name, members in sets.items()},
        pairs_checked=len(pairs),
        overlaps=tuple(overlaps),
    )


def assert_no_patient_leakage(
    cohorts: Mapping[str, Iterable[str]],
    must_be_disjoint: Sequence[Tuple[str, str]] | None = None,
) -> LeakageReport:
    """Raise :class:`LeakageError` on any overlap; return the report otherwise.

    This is the form that belongs immediately after every manifest build. Brief
    §3 law 10: a build that "finished" is not a build that is correct, and
    patient leakage is the one defect that invalidates every number downstream
    of it without changing anything visible in the logs.
    """
    report = check_patient_disjointness(cohorts, must_be_disjoint)
    if not report.clean:
        details = "; ".join(item.describe() for item in report.overlaps)
        raise LeakageError(
            f"patient leakage across {len(report.overlaps)} pair(s): {details}"
        )
    return report


def check_sample_grouping(
    cohort_of_sample: Mapping[str, str],
    patient_of_sample: Mapping[str, str],
) -> LeakageReport:
    """Check that every patient's samples sit in exactly one cohort.

    The dual of :func:`check_patient_disjointness`, and worth running as well as
    it rather than instead of it: this one catches the case where the cohort
    *definitions* are disjoint but the manifest rows were assigned per sample,
    which is the failure mode a per-patient assignment table cannot exhibit but
    a hand-edited manifest can.
    """
    by_patient: Dict[str, set] = {}
    for sample, cohort in cohort_of_sample.items():
        patient = patient_of_sample.get(sample)
        if patient is None:
            raise KeyError(f"sample {sample!r} has no patient")
        by_patient.setdefault(str(patient), set()).add(str(cohort))
    straddling = {patient for patient, found in by_patient.items() if len(found) > 1}
    overlaps: List[Overlap] = []
    if straddling:
        overlaps.append(
            Overlap(
                left="<any cohort>",
                right="<another cohort>",
                n_patients=len(straddling),
                digest=_digest(straddling),
            )
        )
    return LeakageReport(
        cohort_sizes={"patients": len(by_patient)},
        pairs_checked=len(by_patient),
        overlaps=tuple(overlaps),
    )
