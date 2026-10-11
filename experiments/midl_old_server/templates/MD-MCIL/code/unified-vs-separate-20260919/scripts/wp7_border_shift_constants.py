#!/usr/bin/env python3
"""Constants for the pre-registered border-shortcut estimator (freeze report §28.3).

Candidate C's residue is a border whose width is a function of the detector's
aspect ratio, and the aspect ratio is correlated with AP/PA. That makes the
border an acquisition-side feature we introduced ourselves (risk 16). The
pre-registered analysis is not "is there a correlation" but **how much of a
train->evaluation gap the correlation could explain**, which needs two things:

1. a fitted dependence of the predicted score on the border features -- that
   cannot exist until a model does; and
2. the **shift in those features between cohorts** -- which can be computed now,
   from metadata alone, and therefore must be, before any result exists.

This script computes (2). Fixing it in advance is what stops the multiplier from
being chosen after the coefficient is known.

Two border features, both pre-registered, because they are not the same thing:

* ``pad_fraction`` -- continuous, and nearly flat across views at the median;
* ``zero_border`` -- the indicator that an image needed no border at all. This
  is a **step**, and it is where the view signal lives: 21 of 134 PA rows
  against 1 of 466 AP rows. A continuous correlation test averages a step away,
  which is why the categorical feature is registered separately rather than
  treated as a special case of the first.

Per-view border statistics are measured on 600 seeded included rows
(2026-09-08 21:10, JPEG headers only). Cohort composition comes from
``rows_from_records`` -- the served rows, not the manifest files' row counts.

Usage:
    python3 scripts/wp7_border_shift_constants.py
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from remcil.data.manifest_dataset import rows_from_records  # noqa: E402

MANIFESTS = pathlib.Path(
    "@LICENSED_ROOT@/CIL/data/benchmark_v0.1.0/manifests"
)
#: absolute, like every other WP-7 script: the journals live beside the project
#: root, not beside the git root, and `ROOT.parent` is not that place.
JOURNALS = pathlib.Path("@WORKSPACE@/MD-MCIL/audit_workspace/wp7")
CLASSES = [f"c{i}" for i in range(18)]

#: mean pad fraction by view, measured 2026-09-08 21:10 on n = 466 / 134
PAD_MEAN = {"frontal_ap": 0.1565, "frontal_pa": 0.1281}
#: P(the image needed no border at all) by view, same sample
ZERO_RATE = {"frontal_ap": 1 / 466, "frontal_pa": 21 / 134}

TRAIN = ("mimic_t0_train", "mimic_t1_train", "mimic_t2_train")
EVAL = ("mimic_t0_dev", "mimic_silver_test", "mimic_expert_test")


def composition(name: str) -> tuple[int, dict[str, float]]:
    """(served rows, view shares) for one cohort, through the code that defines it."""
    with (MANIFESTS / f"{name}.csv").open(newline="") as handle:
        records = list(csv.DictReader(handle))
    included = {row.dicom_id for row in rows_from_records(records, CLASSES)}
    counts: dict[str, int] = {}
    for record in records:
        if record["dicom_id"] in included:
            view = record["selected_view"] or "unknown"
            counts[view] = counts.get(view, 0) + 1
    total = sum(counts.values())
    return total, {view: n / total for view, n in counts.items()}


def features(share: dict[str, float]) -> tuple[float, float]:
    pad = sum(PAD_MEAN.get(v, 0.0) * s for v, s in share.items())
    zero = sum(ZERO_RATE.get(v, 0.0) * s for v, s in share.items())
    return pad, zero


def main() -> int:
    table: dict[str, dict] = {}
    print(f"{'cohort':<20}{'served':>8}{'AP share':>10}{'E[pad]':>10}{'P(zero)':>10}")
    print("-" * 58)
    for name in TRAIN + EVAL:
        total, share = composition(name)
        pad, zero = features(share)
        table[name] = {
            "served": total,
            "ap_share": share.get("frontal_ap", 0.0),
            "expected_pad_fraction": pad,
            "p_zero_border": zero,
        }
        print(
            f"{name:<20}{total:>8,}{share.get('frontal_ap', 0.0):>10.4f}"
            f"{pad:>10.5f}{zero:>10.5f}"
        )

    print()
    print(f"{'shift':<34}{'d AP':>9}{'d E[pad]':>11}{'d P(zero)':>11}")
    print("-" * 65)
    shifts: dict[str, dict] = {}
    for train in TRAIN:
        for evaluation in EVAL:
            key = f"{train} -> {evaluation}"
            delta = {
                "d_ap_share": table[evaluation]["ap_share"] - table[train]["ap_share"],
                "d_expected_pad_fraction": table[evaluation]["expected_pad_fraction"]
                - table[train]["expected_pad_fraction"],
                "d_p_zero_border": table[evaluation]["p_zero_border"]
                - table[train]["p_zero_border"],
            }
            shifts[key] = delta
            print(
                f"{key:<34}{delta['d_ap_share']:>+9.4f}"
                f"{delta['d_expected_pad_fraction']:>+11.6f}"
                f"{delta['d_p_zero_border']:>+11.6f}"
            )

    print()
    print(
        "The bias estimate is the fitted slope times the shift above, per class and\n"
        "per stage: b_pad x d E[pad] + b_zero x d P(zero). Both slopes come from the\n"
        "run; both shifts are fixed here, before the run exists.\n"
        "\n"
        "NOTE ON SIGN. DM-006's +7.71 pp AP enrichment is measured over *all images*\n"
        "in the official release. These shifts are over the *served* rows -- one\n"
        "canonical frontal per study, after the view rule and the exclusions -- and\n"
        "on that population our evaluation cohorts are **less** AP than train, not\n"
        "more. Both numbers are true; they are about different populations, and it\n"
        "is this one that multiplies a slope fitted on served images."
    )
    out = JOURNALS / "border_shift_constants.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(
        json.dumps(
            {
                "per_view": {"pad_mean": PAD_MEAN, "zero_rate": ZERO_RATE},
                "cohorts": table,
                "shifts": shifts,
            },
            indent=2,
        )
    )
    print(f"\nwritten: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
