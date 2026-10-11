"""One mechanism for every way a manifest row can exist but not be usable.

Three findings arrived by three different routes and are the same thing:

* a MIMIC image whose file is **absent** or whose sha256 disagrees with the
  release's own digest (10 rows, all in train pools);
* a CT volume whose **air peak** misses the -1000 +/- 50 band (6 of 200 sampled);
* a CT volume whose **body bounding box** is physically implausible (2 of 200).

In each case the manifest has a row and the runtime cannot honestly serve it. The
danger they share is not a crash -- it is the opposite. **A run that quietly
trains on fewer samples than its manifest declares does not fail; it produces a
number.** That number is then compared against another run whose quiet losses
were different. Under-training without an error is more dangerous than crashing,
because crashing is self-reporting.

So: every unusable row is recorded here, per cohort and per reason, the ledger
goes into the run manifest, and **the total is checked against a pre-registered
budget that hard-fails when exceeded**.

**Blocking and advisory are kept apart, and the distinction is not cosmetic.**

* **Blocking** -- the row cannot be served at all. It counts against the budget.
* **Advisory** -- the row is served, and something about it is flagged pending a
  ruling. DM-007 R7 and DM-009 R2 both say *quarantine, neither exclude nor
  accept*, so an advisory flag must not silently shrink the training set. It is
  counted, reported, and carried.

Collapsing the two would either throw away data on an unruled flag or hide a
genuine loss behind a large advisory count. Both are worse than carrying two
numbers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

#: the row cannot be served; counts against the budget
BLOCKING_REASONS: frozenset[str] = frozenset(
    {
        "file_absent",
        "checksum_mismatch",
        "read_failure",
        "decode_failure",
        "shape_invalid",
    }
)

#: the row is served and flagged, pending a ruling; never silently dropped
ADVISORY_REASONS: frozenset[str] = frozenset(
    {
        "air_peak_fail",
        "body_box_implausible",
        "orientation_fail",
    }
)

#: the check ran, returned a value, and the value is not a measurement of the
#: quantity the check names. **Not a failure of the row and not a clean row**:
#: a fourth state, counted on its own (DM-010 appendix A.3).
#:
#: Folding it into ``ADVISORY_REASONS`` would charge an instrument's defect to
#: the volume and inflate the failure count; folding it into ``CLEAN_STATUSES``
#: would claim a measurement that does not exist. It is the same distinction
#: DM-010 §6.2 already draws between "not checked" and "checked and fine", one
#: step further along: **checked, and the reading is not of the named quantity.**
INSTRUMENT_INVALID_REASONS: frozenset[str] = frozenset(
    {
        "air_peak_instrument_invalid",
    }
)


class QuarantineError(RuntimeError):
    """Raised when quarantine exceeds its pre-registered budget."""


#: ``qc_status`` values that mean the row is already known to be unusable or
#: flagged, mapped to the reason they correspond to. This is what makes the
#: **pre-flight** check possible: the manifest already carries the verdict WP-7
#: wrote, so the ledger can be computed from the manifest alone, without opening
#: a single image or volume. A run therefore learns it would breach its budget
#: before the first forward pass instead of in the twelfth epoch.
QC_STATUS_REASONS: Mapping[str, str] = {
    "file_absent": "file_absent",
    "checksum_mismatch": "checksum_mismatch",
    "read_failure": "read_failure",
    "decode_failure": "decode_failure",
    "shape_invalid": "shape_invalid",
    "flagged_air_peak": "air_peak_fail",
    "flagged_body_box": "body_box_implausible",
    "flagged_orientation": "orientation_fail",
    "instrument_invalid_air_peak": "air_peak_instrument_invalid",
}

#: ``qc_status`` values that carry no verdict yet. ``pending`` is legal on a 2D
#: row forever -- MIMIC JPGs are never converted -- and legal on a 3D row only
#: until WP-7 has run. It is counted and reported separately rather than folded
#: into either bucket, because "not checked" and "checked and fine" are
#: different facts and a pre-flight that conflated them would pass on a corpus
#: nobody had looked at.
UNVERDICTED_STATUSES: frozenset[str] = frozenset({"", "pending"})

#: ``qc_status`` values that mean checked and usable
CLEAN_STATUSES: frozenset[str] = frozenset({"ok"})


def reasons_for_status(status: str) -> Tuple[str, ...]:
    """Quarantine reasons named by one ``qc_status`` cell.

    A row may carry more than one advisory flag, joined with ``+`` by the WP-7
    backfill, so this returns a tuple. An unknown token raises rather than being
    ignored: a status nobody mapped is exactly the silent loss the ledger exists
    to prevent (brief §3 law 15 -- the assertion lands on the behaviour, and the
    behaviour here is "some string appeared in the column").
    """
    text = str(status or "")
    if text in UNVERDICTED_STATUSES or text in CLEAN_STATUSES:
        return ()
    reasons: List[str] = []
    for token in text.split("+"):
        token = token.strip()
        if not token or token in CLEAN_STATUSES:
            continue
        reason = QC_STATUS_REASONS.get(token)
        if reason is None:
            raise QuarantineError(
                f"qc_status {token!r} is not mapped to a quarantine reason; map "
                "it in QC_STATUS_REASONS before it can appear in a manifest, so "
                "that nothing lands in an unclassified bucket"
            )
        reasons.append(reason)
    return tuple(reasons)


@dataclass(frozen=True)
class QuarantineBudget:
    """Pre-registered ceilings. Proposed by the agent, approved by the user.

    ``eval_blocking_share`` is **zero** on purpose and it is currently satisfied:
    dev and every test cohort have no defective row today. A non-zero allowance
    for an evaluation cohort would let a metric move because a file went missing,
    which is exactly the confusion the whole ledger exists to prevent. Zero is
    achievable here, so zero is what is pre-registered.

    ``per_class_positive_share`` exists because a global percentage can hide a
    class-specific wipeout: 0.5% of a train pool is a large number of rows, and
    if they were all the positives of one scarce class the aggregate check would
    pass while the class became untrainable. **It applies to train cohorts only** --
    an evaluation cohort's ceiling is already zero, so a per-class rule there
    could only be looser than the rule it sits under.

    It is also, on today's numbers, **the one that fires first**, and that is by
    design rather than by accident. ``Pericardial Effusion`` has 510 observed
    positives in the T0 train pool, so 2% of them is 10 rows; the 0.5% cohort
    ceiling on that same pool is about 153 rows, of which roughly 11 would be
    positives of that class if losses were spread uniformly. The two rules bite
    at nearly the same point for a class of that prevalence, and the per-class
    rule bites strictly earlier for anything scarcer -- which is the direction
    that matters, because the scarce classes are the ones a benchmark loses first
    and notices last.

    ``train_blocking_warn_share`` is not a ceiling. Today's worst train cohort
    sits at 0.017% and the ceiling is 0.5% -- a factor of thirty of empty space,
    which means a breaker that far from the operating point gives no early
    signal at all. The warning band turns that cliff into a gradient: crossing it
    does not stop the run, it obliges the run record to report the crossing
    prominently and obliges a written explanation of what changed.
    """

    #: blocking share allowed in a train cohort
    train_blocking_share: float = 0.005
    #: blocking share in a train cohort above which the run must report loudly
    train_blocking_warn_share: float = 0.001
    #: blocking share allowed in dev or any test cohort
    eval_blocking_share: float = 0.0
    #: share of a class's observed positives that may be lost in a train cohort
    per_class_positive_share: float = 0.02

    @staticmethod
    def is_evaluation(cohort: str) -> bool:
        return cohort.endswith(("_dev", "_test", "dev", "test"))

    def limit_for(self, cohort: str) -> float:
        return (
            self.eval_blocking_share
            if self.is_evaluation(cohort)
            else self.train_blocking_share
        )

    def warn_at(self, cohort: str) -> Optional[float]:
        """The warning band, or ``None`` where a band would be meaningless.

        An evaluation cohort's ceiling is zero, so there is no room below it to
        warn in: the first lost row is already a failure.
        """
        return None if self.is_evaluation(cohort) else self.train_blocking_warn_share

    def to_dict(self) -> dict:
        return {
            "train_blocking_share": self.train_blocking_share,
            "train_blocking_warn_share": self.train_blocking_warn_share,
            "eval_blocking_share": self.eval_blocking_share,
            "per_class_positive_share": self.per_class_positive_share,
            "per_class_scope": "train cohorts only",
        }


@dataclass
class QuarantineLedger:
    """Accumulates unusable rows, per cohort and reason. Carries no identifier."""

    #: rows declared by the manifest, per cohort
    declared: Dict[str, int] = field(default_factory=dict)
    #: observed positives per (cohort, class), for the per-class floor
    declared_positives: Dict[Tuple[str, str], int] = field(default_factory=dict)
    _blocking: Dict[Tuple[str, str], int] = field(default_factory=dict)
    _advisory: Dict[Tuple[str, str], int] = field(default_factory=dict)
    #: rows where a check ran and its reading is not of the quantity it names
    _instrument_invalid: Dict[Tuple[str, str], int] = field(default_factory=dict)
    _lost_positives: Dict[Tuple[str, str], int] = field(default_factory=dict)
    #: rows whose ``qc_status`` carries no verdict yet, per cohort. Only the
    #: pre-flight fills this; the runtime ledger learns verdicts by trying.
    unverdicted: Dict[str, int] = field(default_factory=dict)

    def declare(self, cohort: str, rows: int, positives: Mapping[str, int]) -> None:
        self.declared[cohort] = rows
        for name, count in positives.items():
            self.declared_positives[(cohort, name)] = int(count)

    def record(
        self, cohort: str, reason: str, positive_classes: Iterable[str] = ()
    ) -> None:
        """Record one unusable or flagged row.

        ``positive_classes`` are the classes this row was an observed positive
        for. They are only consumed for a blocking reason -- an advisory row is
        still served, so its positives are not lost.
        """
        if reason in BLOCKING_REASONS:
            key = (cohort, reason)
            self._blocking[key] = self._blocking.get(key, 0) + 1
            for name in positive_classes:
                pair = (cohort, name)
                self._lost_positives[pair] = self._lost_positives.get(pair, 0) + 1
        elif reason in ADVISORY_REASONS:
            key = (cohort, reason)
            self._advisory[key] = self._advisory.get(key, 0) + 1
        elif reason in INSTRUMENT_INVALID_REASONS:
            key = (cohort, reason)
            self._instrument_invalid[key] = self._instrument_invalid.get(key, 0) + 1
        else:
            raise QuarantineError(
                f"unknown quarantine reason {reason!r}; a reason must be declared "
                "in BLOCKING_REASONS, ADVISORY_REASONS or "
                "INSTRUMENT_INVALID_REASONS before it can be used, "
                "so that nothing lands in an unclassified bucket"
            )

    def blocking_total(self, cohort: str) -> int:
        return sum(n for (c, _), n in self._blocking.items() if c == cohort)

    def advisory_total(self, cohort: str) -> int:
        return sum(n for (c, _), n in self._advisory.items() if c == cohort)

    def instrument_invalid_total(self, cohort: str) -> int:
        return sum(n for (c, _), n in self._instrument_invalid.items() if c == cohort)

    def warnings_against(self, budget: QuarantineBudget) -> List[str]:
        """Train cohorts inside the ceiling but past the warning band.

        Not a failure. The run continues and the run record must carry these
        lines prominently, with a written explanation of what changed -- the
        point of the band is that 0.017% to 0.5% is thirty-fold of empty space
        and a breaker that far away gives no early signal.
        """
        lines: List[str] = []
        for cohort, rows in sorted(self.declared.items()):
            if rows <= 0:
                continue
            band = budget.warn_at(cohort)
            if band is None:
                continue
            blocked = self.blocking_total(cohort)
            share = blocked / rows
            if band < share <= budget.limit_for(cohort):
                lines.append(
                    f"{cohort}: {blocked}/{rows} rows unusable ({share:.4%}) is "
                    f"past the {band:.4%} warning band and still inside the "
                    f"{budget.limit_for(cohort):.4%} ceiling. This run may "
                    "proceed and this line must be explained in writing."
                )
        return lines

    def assert_within(self, budget: QuarantineBudget) -> dict:
        """Hard-fail if any cohort exceeds its budget. Returns a report.

        Warnings are returned in the report, never raised: the warning band is a
        gradient in front of the cliff, not a second cliff.
        """
        violations = []
        for cohort, rows in sorted(self.declared.items()):
            if rows <= 0:
                continue
            blocked = self.blocking_total(cohort)
            share = blocked / rows
            limit = budget.limit_for(cohort)
            if share > limit:
                violations.append(
                    f"{cohort}: {blocked}/{rows} rows unusable ({share:.4%}) "
                    f"exceeds the pre-registered {limit:.4%}"
                )
        for (cohort, name), count in sorted(self._instrument_invalid.items()):
            # An evaluation cohort's ceiling is zero, and a ceiling cannot be
            # evaluated on a row nobody measured. On a train cohort this is
            # recorded and reported; on dev or a test cohort it is the same
            # failure as a lost row, because in both cases the run cannot say
            # what the cohort contains (ruled 2026-09-08; DM-010 appendix A.3).
            if not budget.is_evaluation(cohort):
                continue
            declared = self.declared.get(cohort, 0)
            violations.append(
                f"{cohort}: {count}/{declared} rows carry {name!r} -- the check "
                "ran and its reading is not of the quantity it names, so the "
                "zero ceiling on an evaluation cohort cannot be evaluated. Fix "
                "the instrument and re-verdict; do not reclassify the rows"
            )
        for (cohort, name), lost in sorted(self._lost_positives.items()):
            # Train cohorts only. An evaluation cohort already sits under a zero
            # ceiling, so a 2% per-class rule there could only be the looser of
            # the two and would never be the binding constraint.
            if budget.is_evaluation(cohort):
                continue
            declared = self.declared_positives.get((cohort, name), 0)
            if declared <= 0:
                continue
            share = lost / declared
            if share > budget.per_class_positive_share:
                violations.append(
                    f"{cohort}/{name}: {lost}/{declared} observed positives "
                    f"unusable ({share:.4%}) exceeds the pre-registered "
                    f"{budget.per_class_positive_share:.4%}"
                )
        if violations:
            raise QuarantineError(
                "quarantine exceeds its pre-registered budget, so this run would "
                "train on materially less data than its manifest declares:\n  "
                + "\n  ".join(violations)
            )
        return self.to_dict(budget)

    def to_dict(self, budget: Optional[QuarantineBudget] = None) -> dict:
        """Report-safe: counts, shares and reasons only, never an identifier."""
        payload: dict = {
            "declared_rows": dict(sorted(self.declared.items())),
            "blocking": {
                f"{cohort}|{reason}": count
                for (cohort, reason), count in sorted(self._blocking.items())
            },
            "advisory": {
                f"{cohort}|{reason}": count
                for (cohort, reason), count in sorted(self._advisory.items())
            },
            "instrument_invalid": {
                f"{cohort}|{reason}": count
                for (cohort, reason), count in sorted(self._instrument_invalid.items())
            },
            "blocking_share": {
                cohort: round(self.blocking_total(cohort) / rows, 8)
                for cohort, rows in sorted(self.declared.items())
                if rows > 0
            },
            "lost_positives": {
                f"{cohort}|{name}": count
                for (cohort, name), count in sorted(self._lost_positives.items())
            },
        }
        if self.unverdicted:
            payload["unverdicted_rows"] = dict(sorted(self.unverdicted.items()))
        if budget is not None:
            payload["budget"] = budget.to_dict()
            payload["warnings"] = self.warnings_against(budget)
        return payload


# ---------------------------------------------------------------------------
# pre-flight
# ---------------------------------------------------------------------------
def preflight_ledger(
    cohorts: Mapping[str, Sequence[Tuple[str, Sequence[str]]]],
) -> QuarantineLedger:
    """Build a ledger from ``qc_status`` alone -- no image or volume is opened.

    ``cohorts`` maps a cohort name to its included rows, each row given as
    ``(qc_status, positive_class_names)``. Both come straight out of the
    manifest, which is why this is nearly free: the manifests are already read to
    build the datasets, and WP-7 has already written its verdict into the column.

    This is the whole argument for checking the budget **before** the first
    forward pass. A ledger accumulated during training only reaches its final
    value at the end of an epoch, so a run that will breach its ceiling discovers
    it after hours of compute -- or, worse, discovers it on the twelfth epoch
    because the twelfth was the first to touch the bad shard. The manifest knows
    the answer at second zero.
    """
    ledger = QuarantineLedger()
    for cohort, rows in cohorts.items():
        positives: Dict[str, int] = {}
        for _, names in rows:
            for name in names:
                positives[name] = positives.get(name, 0) + 1
        ledger.declare(cohort, len(rows), positives)
        pending = 0
        for status, names in rows:
            if str(status or "") in UNVERDICTED_STATUSES:
                pending += 1
                continue
            for reason in reasons_for_status(status):
                ledger.record(cohort, reason, names)
        if pending:
            ledger.unverdicted[cohort] = pending
    return ledger


def preflight(
    cohorts: Mapping[str, Sequence[Tuple[str, Sequence[str]]]],
    budget: QuarantineBudget,
) -> dict:
    """Pre-flight the quarantine budget. Raises before a run starts, or reports.

    Returns the same report shape as :meth:`QuarantineLedger.assert_within`, with
    ``unverdicted_rows`` alongside. Unverdicted rows are **not** treated as
    losses: on the 2D side ``pending`` is the permanent, correct value, and
    guessing at the 3D side would replace a measurement with an assumption
    (brief §3 law 12).
    """
    return preflight_ledger(cohorts).assert_within(budget)
