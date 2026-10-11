"""WP-5 -- mechanical check of the brief's admission thresholds. Metadata only.

Reads the WP-4 report and decides, per (cohort, class, polarity), whether the
protocol as pre-registered is admissible. Nothing here is a judgement call: the
thresholds come from brief §WP-5 and the counts come from WP-4. The output is a
verdict per cell plus an overall PASS/FAIL, so that "the freeze report was
written" and "the protocol clears its thresholds" stay separate claims
(brief §3 law 10).

Thresholds, verbatim from §WP-5:

* stage train: ≥200 positives per class
* dev: ≥20 per class, 50 preferred
* test: ≥25 per class, 50 preferred
* "每类必须同时有足够阴性" -- each class must *also* have enough negatives

**One interpretation is flagged, not hidden.** The brief states the dev/test
numbers without saying whether they bound positives only or both polarities,
and gives no number at all for negatives. This script applies the same numbers
to negatives, on the reading that "同时" means the same bar applies to both --
which is also the only reading under which the numbers do their job, since a
class with 400 positives and 3 negatives is exactly as unusable as one with 3
positives. Brief §4 makes any threshold the user's decision, so the negative
threshold is reported as `interpretation: same-as-positive` and can be changed
in one place.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Dict, List

TRAIN_MIN_POSITIVE = 200
DEV_MIN = 20
DEV_PREFERRED = 50
TEST_MIN = 25
TEST_PREFERRED = 50

#: Ruled 2026-09-07. The four cells below are **accepted and disclosed**, not
#: repaired: they sit in test cohorts, and test is not ours to grow. Three of
#: them are in the expert (gold) cohort, where the shortfall is structural --
#: gold labels cannot be manufactured, so no auxiliary cohort substitutes for
#: them. The saturation they express is handled at the metric layer instead
#: (§9.3: AUROC primary for the 2D shared classes, a prevalence baseline printed
#: beside every AP, low-support cells flagged and barred from carrying
#: between-method conclusions).
#:
#: This list is what keeps law 10 alive here. Anything that fails and is *not*
#: on it still fails the whole check; the exceptions are named one by one, so a
#: new shortfall can never hide behind an accepted old one.
ACCEPTED_EXCEPTIONS = {
    ("silver test (native_2d)", "Atelectasis", "negative"),
    ("expert test (native_2d, gold)", "Atelectasis", "negative"),
    ("expert test (native_2d, gold)", "Consolidation", "negative"),
    ("expert test (native_2d, gold)", "Lung Opacity", "negative"),
}


def verdict(count: int, minimum: int, preferred: int) -> str:
    if count < minimum:
        return "FAIL"
    if count < preferred:
        return "PASS_BELOW_PREFERRED"
    return "PASS"


def check_stage_train(report: dict) -> List[dict]:
    """Per-stage, per-source train pools against the ≥200-positive bar."""
    rows: List[dict] = []
    for source, key, count_key in (
        ("native_2d", "stage_pools_after_dm008", "studies_in_pool"),
        ("native_3d", "stage_pools", "scans"),
    ):
        block = report["mimic_cxr_jpg" if source == "native_2d" else "ct_rate"][key]
        for stage, pool in sorted(block.items()):
            for cls in pool["supervision_domain"]:
                positives = pool["positives"][cls]
                negatives = pool["negatives"][cls]
                rows.append(
                    {
                        "cohort": f"{stage} train ({source})",
                        "class": cls,
                        "positives": positives,
                        "negatives": negatives,
                        "pool_size": pool[count_key],
                        "positive_verdict": verdict(
                            positives, TRAIN_MIN_POSITIVE, TRAIN_MIN_POSITIVE
                        ),
                        "negative_verdict": verdict(
                            negatives, TRAIN_MIN_POSITIVE, TRAIN_MIN_POSITIVE
                        ),
                    }
                )
    return rows


def check_eval_cohorts(report: dict) -> List[dict]:
    """dev and test cohorts, both sources, both polarities.

    2D counts come from the four-state tables, so ``uncertain`` and ``blank`` are
    visible next to the two observed states and can never be mistaken for
    negatives (law 1).
    """
    rows: List[dict] = []
    mimic = report["mimic_cxr_jpg"]
    for name, minimum, preferred, table in (
        (
            "dev (native_2d)",
            DEV_MIN,
            DEV_PREFERRED,
            mimic["four_state_counts_by_cohort"]["dev"],
        ),
        (
            "silver test (native_2d)",
            TEST_MIN,
            TEST_PREFERRED,
            mimic["four_state_counts_by_cohort"]["silver_test"],
        ),
        (
            "expert test (native_2d, gold)",
            TEST_MIN,
            TEST_PREFERRED,
            mimic["expert_four_state_counts"],
        ),
    ):
        for cls, counts in sorted(table.items()):
            rows.append(
                {
                    "cohort": name,
                    "class": cls,
                    "positives": counts["positive"],
                    "negatives": counts["negative"],
                    "uncertain": counts["uncertain"],
                    "blank": counts["blank"],
                    "positive_verdict": verdict(counts["positive"], minimum, preferred),
                    "negative_verdict": verdict(counts["negative"], minimum, preferred),
                }
            )
    ctrate = report["ct_rate"]
    for name, minimum, preferred, key in (
        ("dev (native_3d)", DEV_MIN, DEV_PREFERRED, "dev"),
        ("locked test (native_3d)", TEST_MIN, TEST_PREFERRED, "locked_test"),
    ):
        for cls, counts in sorted(ctrate["scan_counts_by_cohort"][key].items()):
            rows.append(
                {
                    "cohort": name,
                    "class": cls,
                    "positives": counts["positive"],
                    "negatives": counts["negative"],
                    "uncertain": 0,
                    "blank": 0,
                    "positive_verdict": verdict(counts["positive"], minimum, preferred),
                    "negative_verdict": verdict(counts["negative"], minimum, preferred),
                }
            )
    return rows


def summarise(rows: List[dict]) -> Dict[str, object]:
    failures = [
        {
            "cohort": row["cohort"],
            "class": row["class"],
            "polarity": polarity,
            "count": row[f"{polarity}s"],
        }
        for row in rows
        for polarity in ("positive", "negative")
        if row[f"{polarity}_verdict"] == "FAIL"
    ]
    below = [
        {
            "cohort": row["cohort"],
            "class": row["class"],
            "polarity": polarity,
            "count": row[f"{polarity}s"],
        }
        for row in rows
        for polarity in ("positive", "negative")
        if row[f"{polarity}_verdict"] == "PASS_BELOW_PREFERRED"
    ]
    accepted = [
        item
        for item in failures
        if (item["cohort"], item["class"], item["polarity"]) in ACCEPTED_EXCEPTIONS
    ]
    unaccepted = [item for item in failures if item not in accepted]
    if unaccepted:
        overall = "FAIL"
    elif accepted:
        overall = "PASS_WITH_RECORDED_EXCEPTIONS"
    else:
        overall = "PASS"
    return {
        "cells_checked": 2 * len(rows),
        "failures": failures,
        "accepted_exceptions": accepted,
        "unaccepted_failures": unaccepted,
        "below_preferred": below,
        "overall": overall,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wp4-report", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    report = json.loads(args.wp4_report.read_text())
    rows = check_stage_train(report) + check_eval_cohorts(report)
    payload = {
        "generated_by": "scripts/protocol_freeze_check.py",
        "thresholds": {
            "stage_train_min_positive": TRAIN_MIN_POSITIVE,
            "dev_min": DEV_MIN,
            "dev_preferred": DEV_PREFERRED,
            "test_min": TEST_MIN,
            "test_preferred": TEST_PREFERRED,
            "negative_threshold_interpretation": "same-as-positive (see module docstring)",
        },
        "rows": rows,
        "summary": summarise(rows),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.out)
    summary = payload["summary"]
    print(f"overall: {summary['overall']}")
    print(f"unaccepted failures: {len(summary['unaccepted_failures'])}")
    for item in summary["unaccepted_failures"]:
        print(
            f"  FAIL  {item['cohort']:<32} {item['class']:<20} "
            f"{item['polarity']}={item['count']}"
        )
    for item in summary["accepted_exceptions"]:
        print(
            f"  accepted (2026-09-07)  {item['cohort']:<32} {item['class']:<20} "
            f"{item['polarity']}={item['count']}"
        )
    for item in summary["below_preferred"]:
        print(
            f"  below preferred  {item['cohort']:<32} {item['class']:<20} "
            f"{item['polarity']}={item['count']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
