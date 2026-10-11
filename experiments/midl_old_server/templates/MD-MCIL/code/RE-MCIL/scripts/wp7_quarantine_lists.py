"""Derive the quarantine lists for a conversion batch from its journal.

Three verdict columns leave the conversion and only two of them ever became a
list. ``scripts/wp7_convert_ct.py`` writes ``hu_air_peak_quarantine.csv`` and
``body_bbox_quarantine.csv``; ``orientation_verdict`` is written into every
journal row and every sidecar row and then never tabulated anywhere. A verdict
that exists per row and nowhere as a set cannot be counted against a ceiling,
cannot be handed to a human, and cannot be shown to have been looked at. That
state is not a smaller version of having a list; it is not having one.

This script is the single place the lists come from, and it works from the
**journal** rather than from the sidecar, because the journal carries
``air_peak_as_stored`` and the per-value clamp histogram and the sidecar does
not -- and the four-state air-peak classification needs the value, not just the
verdict.

It is deliberately *not* part of the conversion. ``wp7_convert_ct.py`` and the
three modules it names in ``PIPELINE_SOURCES`` are digested into
``pipeline_code_sha256``, which is stamped on every converted row and asserted
uniform across batches; editing any of them obliges a re-conversion of every
batch already written. Deriving the lists after the fact from a record the
conversion already produced costs nothing and moves no digest.

Two further things it fixes about the originals:

* the batch **tag** is in the filename. The conversion writes the quarantine
  CSVs to fixed names while writing the sidecar to a tagged one, so a second
  batch overwrites the first batch's lists in place -- a derived record
  destroyed silently, which is brief §3 law 6 pointed at a table instead of at
  raw data.
* the air-peak column carries four states, not two (``remcil.data.qc_instrument``).

Usage::

    python3 scripts/wp7_quarantine_lists.py \
        --journal audit_workspace/wp7/ctrate_convert_rows_batch1.jsonl \
        --tag batch1 --out-dir audit_workspace/wp7
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.qc_instrument import (  # noqa: E402
    AIR_PEAK_INSTRUMENT_INVALID_BELOW_HU,
    AIR_PEAK_STATES,
    air_peak_state,
)

#: verdict column -> (output stem, extra columns carried beside the verdict)
LISTS = (
    ("hu_air_peak_state", "hu_air_peak_quarantine", ("air_peak_as_stored",)),
    ("body_box_verdict", "body_bbox_quarantine", ()),
    ("orientation_verdict", "orientation_quarantine", ("orientation_unanimous",)),
)


def load(journal: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with journal.open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            row["hu_air_peak_state"] = air_peak_state(
                row["hu_air_peak_qc"], row.get("air_peak_as_stored")
            )
            rows.append(row)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--journal", required=True, action="append", type=Path)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    rows: List[Dict[str, object]] = []
    for journal in args.journal:
        rows.extend(load(journal))
    if not rows:
        raise SystemExit("no journal rows")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, object] = {
        "generated_by": "scripts/wp7_quarantine_lists.py",
        "tag": args.tag,
        "journals": [str(p) for p in args.journal],
        "rows": len(rows),
        "air_peak_instrument_invalid_below_hu": AIR_PEAK_INSTRUMENT_INVALID_BELOW_HU,
        "air_peak_states": list(AIR_PEAK_STATES),
        "verdicts": {},
    }

    for column, stem, extras in LISTS:
        counts: Counter = Counter()
        per_cohort: Dict[str, Counter] = defaultdict(Counter)
        bad: List[Dict[str, object]] = []
        for row in rows:
            verdict = str(row[column])
            counts[verdict] += 1
            per_cohort[str(row["cohort"])][verdict] += 1
            if verdict != "pass":
                entry = {
                    "reconstruction_id": row["reconstruction_id"],
                    "cohort": row["cohort"],
                    column: verdict,
                    "body_extent_mm": row["body_extent_mm"],
                }
                for extra in extras:
                    entry[extra] = row.get(extra)
                bad.append(entry)
        path = args.out_dir / f"{stem}_{args.tag}.csv"
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite a derived record")
        fields = ["reconstruction_id", "cohort", column, "body_extent_mm", *extras]
        with path.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fields)
            writer.writeheader()
            writer.writerows(bad)
        summary["verdicts"][column] = {
            "total": dict(sorted(counts.items())),
            "per_cohort": {
                c: dict(sorted(v.items())) for c, v in sorted(per_cohort.items())
            },
            "listed": len(bad),
            "path": str(path),
        }
        print(f"[{column}] {len(bad)} listed -> {path}")

    # The four-state air-peak column, for every row and not only the listed
    # ones. The conversion sidecar carries `hu_air_peak_qc` with two states
    # because `air_peak_as_stored` never reaches it, so the backfill needs this
    # table to write an honest `qc_status`. It disappears the day the conversion
    # emits the four states itself -- which costs a re-conversion, so it is a
    # ruling and not a side effect (freeze report §18.3).
    states = args.out_dir / f"ctrate_qc_states_{args.tag}.csv"
    if states.exists():
        raise SystemExit(f"{states} exists; refusing to overwrite a derived record")
    with states.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle, fieldnames=["reconstruction_id", "hu_air_peak_state"]
        )
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {
                    "reconstruction_id": row["reconstruction_id"],
                    "hu_air_peak_state": row["hu_air_peak_state"],
                }
            )
    summary["qc_states_path"] = str(states)
    print(f"[states] {len(rows)} rows -> {states}")

    out = args.out_dir / f"wp7_quarantine_summary_{args.tag}.json"
    out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    print(f"[summary] {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
