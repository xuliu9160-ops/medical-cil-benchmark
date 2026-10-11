#!/usr/bin/env python3
"""Check what the re-conversion was supposed to prove, and what it was supposed to fix.

`pipeline_code_sha256` digests four source files and is documented as "a digest
of the source that decides the bytes". Two of the four -- `volume_qc.py` and
`texture_stats.py` -- decide no bytes: they are measurements over an array the
pipeline has already produced. Repairing the air-peak instrument moved the
digest and obliged a re-conversion, and that re-conversion is the only cheap
test of the claim: every tensor must come back byte-identical.

So this script asserts two different things, and keeping them apart is the
point:

1. **The invariant.** For every reconstruction converted under both digests,
   `processed_checksum` and the texture statistics must be identical. A single
   disagreement means a "measurement-only" module was not measurement-only, and
   the honest response is to widen what the digest is understood to cover, not
   to narrow `PIPELINE_SOURCES`.
2. **The repair.** The air-peak verdicts must move in exactly one direction:
   every row whose old reading was `instrument_invalid` gets a real verdict, and
   no row that was `pass` or `fail` under the old instrument changes. The
   prediction was written into STATE.md §6 and freeze report §18.3 before the
   run finished -- 218 fail, 16,340 pass, 0 instrument_invalid on the overlap.

Usage:
    python3 scripts/wp7_verify_reconversion.py \
        --before <audit_workspace>/wp7/ctrate_convert_rows_batch1.jsonl \
        --after  <audit_workspace>/wp7/ctrate_convert_rows_repaired1.jsonl
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from remcil.data.qc_instrument import air_peak_state

#: measurements that must not move, because nothing that decides them changed
INVARIANT_FLOATS = (
    "native_lap_sd",
    "native_air_sd",
    "native_hf_ratio",
    "native_acorr_r",
    "native_noise_p10",
    "native_soft_tissue_robust_sd",
    "tensor_lap_sd",
    "tensor_air_sd",
    "tensor_hf_ratio",
    "tensor_acorr_r",
    "tensor_noise_p10",
    "tensor_soft_tissue_robust_sd",
)
#: verdicts that must not move either: the repair touched the air peak only
INVARIANT_VERDICTS = ("body_box_verdict", "orientation_verdict")


def load(path: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line]
    return {row["reconstruction_id"]: row for row in rows}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    args = parser.parse_args()

    before = load(args.before)
    after = load(args.after)
    overlap = sorted(set(before) & set(after))
    print(f"before {len(before)}  after {len(after)}  overlap {len(overlap)}")
    print(
        f"digests before {sorted({r['pipeline_code_sha256'][:8] for r in before.values()})}"
    )
    print(
        f"digests after  {sorted({r['pipeline_code_sha256'][:8] for r in after.values()})}"
    )

    failures: list[str] = []

    # ---- 1. the invariant --------------------------------------------------
    checksum_diff = [
        r
        for r in overlap
        if before[r]["processed_checksum"] != after[r]["processed_checksum"]
    ]
    texture_diff = [
        r
        for r in overlap
        if any(
            abs(float(before[r][k]) - float(after[r][k])) > 0 for k in INVARIANT_FLOATS
        )
    ]
    verdict_diff = [
        r
        for r in overlap
        if any(before[r][k] != after[r][k] for k in INVARIANT_VERDICTS)
    ]
    print()
    print(
        f"processed_checksum identical : {len(overlap) - len(checksum_diff)}/{len(overlap)}"
    )
    print(
        f"texture statistics identical : {len(overlap) - len(texture_diff)}/{len(overlap)}"
    )
    print(
        f"body-box / orientation same  : {len(overlap) - len(verdict_diff)}/{len(overlap)}"
    )
    if checksum_diff:
        failures.append(
            f"{len(checksum_diff)} tensors changed bytes under a repair to a "
            "measurement-only module -- pipeline_code_sha256 covers more than "
            "'the source that decides the bytes', and the record must say so"
        )
    if texture_diff:
        failures.append(f"{len(texture_diff)} rows have different texture statistics")
    if verdict_diff:
        failures.append(
            f"{len(verdict_diff)} rows changed a verdict the repair did not touch"
        )

    # ---- 2. the repair -----------------------------------------------------
    moves = Counter()
    for rid in overlap:
        old_state = air_peak_state(
            before[rid]["hu_air_peak_qc"], before[rid]["air_peak_as_stored"]
        )
        moves[(old_state, after[rid]["hu_air_peak_qc"])] += 1
    print()
    print("air-peak state before -> verdict after:")
    for (old_state, new_verdict), count in sorted(moves.items(), key=str):
        print(f"  {old_state:<20} -> {new_verdict:<10} {count}")
    for (old_state, new_verdict), count in moves.items():
        if old_state in {"pass", "fail"} and new_verdict != old_state:
            failures.append(
                f"{count} rows moved {old_state} -> {new_verdict}: the repair was "
                "supposed to reach only readings the instrument had destroyed"
            )
    after_states = Counter(
        air_peak_state(after[rid]["hu_air_peak_qc"], after[rid]["air_peak_as_stored"])
        for rid in after
    )
    print()
    print(f"air-peak states after, all {len(after)} rows: {dict(after_states)}")
    if after_states.get("instrument_invalid"):
        failures.append(
            f"{after_states['instrument_invalid']} rows are still instrument_invalid"
        )

    excluded = sorted(int(after[rid]["air_peak_excluded_voxels"]) for rid in after)
    print(
        f"air_peak_excluded_voxels min/median/max: "
        f"{excluded[0]} / {excluded[len(excluded) // 2]} / {excluded[-1]}"
    )

    print()
    if failures:
        for line in failures:
            print(f"FAIL: {line}")
        return 1
    print("PASS: the invariant held and the repair moved only what it was meant to.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
