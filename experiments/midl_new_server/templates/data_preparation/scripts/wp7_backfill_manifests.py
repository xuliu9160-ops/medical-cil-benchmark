"""WP-7 -- apply the conversion sidecar to the manifests, under the whitelist.

Deliberately a **separate pass** from the conversion. The guarantee this step
exists to give is "the bulk conversion changed only the columns it was allowed
to change", and that guarantee is worth nothing if the same code both makes the
change and defines what was allowed. So:

* the whitelist is `remcil.data.manifest_schema.WP7_BACKFILL_COLUMNS`, a
  constant committed **before** any conversion ran;
* the conversion writes a sidecar table and never touches a manifest;
* this script applies the sidecar and then checks its own output against that
  constant, row by row, raising on the first violation.

Row count, row order and every column outside the whitelist must come out
bit-identical. `raw_checksum` is fill-only: empty may become a digest, a digest
may never become a different digest.

`qc_status` is where the three quarantine routes meet. A row whose air peak
failed, or whose body box is implausible, is marked and **still served** --
DM-007 R7 and DM-009 R2 both say quarantine, neither exclude nor accept -- while
a row that cannot be read at all is marked blocking. The distinction is carried
into the run by `remcil.data.quarantine`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.manifest_schema import (  # noqa: E402
    MANIFEST_COLUMNS,
    WP7_BACKFILL_COLUMNS,
    assert_only_backfill_changed,
    assert_uniform_conversion,
)

#: advisory verdicts: the row is served and flagged (DM-007 R7, DM-009 R2).
#:
#: ``orientation_verdict`` is advisory for the reason DM-010 appendix A.2 gives:
#: the tensor's axis order is set from the source affine and is by construction
#: what the manifest declares, while this check compares **anatomy** against
#: that affine and reports a majority vote of five centroid comparisons. It is a
#: statistic of a tensor, not a statement that the tensor is a different object.
#: Its absence from this map until 2026-09-08 was not a smaller flag -- an
#: orientation failure was mapped to nothing and came out of here as ``ok``.
ADVISORY_STATUS = {
    "hu_air_peak_qc": {"fail": "flagged_air_peak"},
    "body_box_verdict": {
        "implausible_superior_inferior_extent": "flagged_body_box",
        "implausible_anterior_posterior_extent": "flagged_body_box",
        "implausible_left_right_extent": "flagged_body_box",
        "box_spans_full_anterior_posterior_field": "flagged_body_box",
    },
    "orientation_verdict": {"fail": "flagged_orientation"},
}

#: the check ran and its reading is not of the quantity it names. Neither clean
#: nor failed: the fourth state (``remcil.data.qc_instrument``, DM-010 A.3).
INSTRUMENT_INVALID_STATUS = {
    "hu_air_peak_qc": {"instrument_invalid": "instrument_invalid_air_peak"},
}


def qc_status_for(entry: Dict[str, str], previous: str) -> str:
    """The verdict for one converted row.

    A pre-existing blocking status (an absent or corrupt source file) wins: the
    conversion cannot have produced a tensor for a row whose source is missing,
    and if it somehow did, that is the more important fact.
    """
    if previous in {"file_absent", "checksum_mismatch"}:
        return previous
    flags = []
    for mapping_set in (ADVISORY_STATUS, INSTRUMENT_INVALID_STATUS):
        for column, mapping in mapping_set.items():
            flag = mapping.get(str(entry.get(column, "")))
            if flag:
                flags.append(flag)
    return "+".join(sorted(flags)) if flags else "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument(
        "--sidecar",
        required=True,
        action="append",
        type=Path,
        help="a conversion sidecar; repeat once per batch. The bulk conversion "
        "runs in batches as volumes land, and the union of the batches is what "
        "gets asserted uniform and applied -- once, at the end",
    )
    parser.add_argument(
        "--cache-dir",
        required=True,
        type=Path,
        help="the processed tensor cache, checked to cover the sidecar union "
        "exactly. A cached tensor with no sidecar row would be skipped as "
        "already-cached and carried in with no evidence of which pipeline made it",
    )
    parser.add_argument(
        "--qc-states",
        action="append",
        default=[],
        type=Path,
        help="a four-state air-peak table from scripts/wp7_quarantine_lists.py; "
        "repeat once per batch. The conversion sidecar carries a two-state "
        "`hu_air_peak_qc` because `air_peak_as_stored` never reaches it, so "
        "without this table an instrument-invalid reading is written into the "
        "manifest as a failure of the volume. Required while the conversion "
        "still emits two states (freeze report §18.3); every sidecar row must "
        "be covered",
    )
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    sidecar = pd.concat(
        [pd.read_csv(path, dtype=str).fillna("") for path in args.sidecar],
        ignore_index=True,
    )
    # Before a single manifest cell is written: one pipeline, or none of this is
    # applied. Batching is what makes the conversion overlap the download; a
    # mixed cache is the one thing it can cost, and brief §3 law 11 says to
    # catch it with an assertion on the product rather than trust that nothing
    # changed between batches.
    cached_ids = {path.stem for path in args.cache_dir.rglob("*.npy")}
    uniformity = assert_uniform_conversion(
        sidecar.to_dict("records"), cached_ids=cached_ids
    )
    sidecar = sidecar.drop_duplicates("reconstruction_id", keep="last")
    lookup = sidecar.set_index("reconstruction_id").to_dict("index")

    # The four-state override, applied before a single manifest cell is written.
    # Partial coverage raises: a table that silently covered some rows would
    # leave the rest carrying a verdict this one says is wrong, and the manifest
    # would then hold two meanings in one column (brief §3 law 16).
    states_applied = 0
    if args.qc_states:
        states = pd.concat(
            [pd.read_csv(path, dtype=str).fillna("") for path in args.qc_states],
            ignore_index=True,
        ).drop_duplicates("reconstruction_id", keep="last")
        state_of = dict(
            zip(
                states["reconstruction_id"],
                states["hu_air_peak_state"],
                strict=True,
            )
        )
        missing = [key for key in lookup if key not in state_of]
        if missing:
            raise SystemExit(
                f"--qc-states covers {len(lookup) - len(missing)} of {len(lookup)} "
                f"sidecar rows; {len(missing)} have no four-state verdict. Every "
                "row or none: a partial override leaves the column meaning two "
                "different things"
            )
        for key, entry in lookup.items():
            entry["hu_air_peak_qc"] = state_of[key]
            states_applied += 1
    args.out_dir.mkdir(parents=True, exist_ok=True)

    per_manifest: Dict[str, dict] = {}
    digests: Dict[str, str] = {}
    for path in sorted(args.manifest_dir.glob("*.parquet")):
        before = pd.read_parquet(path)
        after = before.copy()
        touched = 0
        for index, row in enumerate(after.to_dict("records")):
            entry = lookup.get(str(row.get("reconstruction_id") or ""))
            if not entry or str(row["exclusion_reason"]):
                continue
            touched += 1
            for column in (
                "processed_path",
                "processed_checksum",
                "preprocessing_id",
                "hu_air_peak_qc",
                "source_spacing_mm",
                "body_extent_mm",
                "body_box_air_fraction",
            ):
                after.iat[index, after.columns.get_loc(column)] = entry.get(column, "")
            after.iat[index, after.columns.get_loc("qc_status")] = qc_status_for(
                entry, str(row["qc_status"])
            )

        # The check, against the constant rather than against the diff.
        summary = assert_only_backfill_changed(
            before.to_dict("records"),
            after.to_dict("records"),
            allowed=WP7_BACKFILL_COLUMNS,
        )
        summary["rows_backfilled"] = touched
        per_manifest[path.stem] = summary

        target = args.out_dir / path.name
        tmp = target.with_suffix(target.suffix + ".part")
        after[list(MANIFEST_COLUMNS)].to_parquet(tmp, index=False)
        os.replace(tmp, target)
        digests[path.stem] = hashlib.sha256(target.read_bytes()).hexdigest()

    payload = {
        "generated_by": "scripts/wp7_backfill_manifests.py",
        "whitelist": list(WP7_BACKFILL_COLUMNS),
        "whitelist_source": "remcil.data.manifest_schema, committed before conversion",
        "sidecar_rows": int(len(sidecar)),
        "sidecar_batches": [path.name for path in args.sidecar],
        "qc_state_tables": [path.name for path in args.qc_states],
        "qc_states_applied": states_applied,
        "conversion_uniformity": uniformity,
        "per_manifest": per_manifest,
        "sha256": digests,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(args.report.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.report)
    total = sum(v["rows_backfilled"] for v in per_manifest.values())
    print(f"backfilled {total} rows across {len(per_manifest)} manifests")
    print(f"whitelist assertion passed on every manifest; report: {args.report}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
