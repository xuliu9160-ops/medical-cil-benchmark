#!/usr/bin/env python3
"""Fix the membership of the `closeout` conversion tag, and check it afterwards.

Brief §3 law 16: a tag denotes a fixed set of rows or it denotes nothing. That
cost `batch1r` its name seven minutes in, and `repaired1` grew from 16,558 to
24,092 for the same reason -- **the converter recomputes its row set on every
invocation** ("included, source present, destination absent"), so what a tag
covers is decided by the state of the cache at the moment it starts and can
drift if anything else touches the cache.

This script gives the second pass a membership that is written down instead of
recomputed:

    --open    enumerate the set once, write it with its digest, refuse to
              overwrite an existing one. The tag now denotes that list.
    --verify  after the pass, reconcile the journal against the list in three
              states -- converted / failed / never attempted -- and report a
              fourth count that must be zero: journalled rows that were never
              in the list, which is drift.

**It deliberately lives outside the conversion pipeline's digest.**
`scripts/wp7_convert_ct.py` is the first entry of that pipeline's
`PIPELINE_SOURCES`, so adding a `--rows` option to the converter would move
`pipeline_code_sha256` -- and `repaired1`'s 24,092 rows are already stamped with
`441b6910…`, which `assert_uniform_conversion` requires the second pass to match.
The freeze window over those four files opened when `repaired1` started and does
not close until `closeout`'s sidecar is written. Enumeration therefore *imports*
the converter and reuses its own manifest lists and `cache_path`, rather than
restating them: a membership defined by a second copy of the rule is a second
rule (freeze report §29).

Restricted output: the row list carries `reconstruction_id`s, so it is written
under `audit_workspace/wp7/` beside the journals and never into git (§11).

Usage:
    python3 scripts/wp7_closeout_rowset.py --open
    python3 scripts/wp7_closeout_rowset.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import pathlib
import sys
import time

ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

JOURNALS = pathlib.Path("@WORKSPACE@/MD-MCIL/audit_workspace/wp7")
MANIFESTS = pathlib.Path(
    "@LICENSED_ROOT@/CIL/data/benchmark_v0.1.0/manifests"
)
MEDIA_ROOT = pathlib.Path(
    "@LICENSED_ROOT@/CIL/raw/ct_rate/source_media/"
    "deeca4d89e9f978d4d1bccd88a55071ddbb146bb/dataset"
)
CACHE_DIR = pathlib.Path("@CACHE_ROOT@/processed")
TAG = "closeout"


def converter():
    """Import the converter read-only, so the rule is not restated here."""
    spec = importlib.util.spec_from_file_location(
        "wp7_convert_ct", ROOT / "scripts/wp7_convert_ct.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def enumerate_rows(
    module, manifests=MANIFESTS, media_root=MEDIA_ROOT, cache_dir=CACHE_DIR
):
    """Exactly the converter's own criterion, evaluated read-only."""
    import pandas as pd

    frames = []
    for name in module.TRAIN_MANIFESTS + module.EVAL_MANIFESTS:
        path = manifests / f"{name}.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame = frame.loc[frame["exclusion_reason"] == ""]
        frames.append(frame.assign(cohort=name))
    pool = pd.concat(frames, ignore_index=True).drop_duplicates("reconstruction_id")

    rows, absent, cached = [], 0, 0
    for entry in pool.to_dict("records"):
        source = media_root / entry["raw_path"].replace("dataset/", "")
        destination = module.cache_path(cache_dir, entry["reconstruction_id"])
        if not source.is_file():
            absent += 1
            continue
        if destination.exists():
            cached += 1
            continue
        rows.append((str(entry["reconstruction_id"]), str(entry["cohort"])))
    rows.sort()
    return rows, {"source_absent": absent, "already_cached": cached}


def rowset_path(out_dir: pathlib.Path, tag: str) -> pathlib.Path:
    return out_dir / f"ctrate_{tag}_rowset.json"


def do_open(out_dir: pathlib.Path, tag: str, module) -> int:
    path = rowset_path(out_dir, tag)
    if path.exists():
        raise SystemExit(
            f"{path.name} already exists: tag {tag!r} has a membership and it is "
            "fixed. Re-opening it is the defect that cost `batch1r` its name. "
            "To convert a different set, use a different tag."
        )
    rows, counts = enumerate_rows(module)
    ids = [r for r, _ in rows]
    by_cohort: dict[str, int] = {}
    for _, cohort in rows:
        by_cohort[cohort] = by_cohort.get(cohort, 0) + 1
    payload = {
        "tag": tag,
        "opened": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "pipeline_code_sha256": module.PIPELINE_CODE_SHA256,
        "criterion": (
            "every included canonical reconstruction across the CT train and "
            "eval manifests whose source file is present and whose cache "
            "destination is absent, evaluated once at this moment"
        ),
        "rows": len(ids),
        "by_cohort": by_cohort,
        "not_selected": counts,
        "rowset_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
        "reconstruction_ids": ids,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))
    print(f"tag {tag!r} opened with {len(ids):,} rows")
    for cohort in sorted(by_cohort):
        print(f"  {cohort:<18}{by_cohort[cohort]:>7,}")
    print(f"  not selected: {counts}")
    print(f"  pipeline_code_sha256 {payload['pipeline_code_sha256']}")
    print(f"  rowset_sha256        {payload['rowset_sha256']}")
    print(f"  written {path}")
    return 0


def do_verify(out_dir: pathlib.Path, tag: str, module) -> int:
    """Reconcile the journal against the declared membership.

    **Why this is a reconciliation and not a per-row status.** The converter
    journals a row only on success: a failure is appended to an in-memory list
    and returns *before* the journal write, and the run report keeps only
    `failures` (a count) and `failure_classes` (names). So no artefact records
    *which* rows failed, and from the journal alone a failed row and a row that
    was never attempted look identical -- which is exactly the merge §8.3.2
    forbids. Rather than guess, this subtracts the report's failure count and
    reports what is left as **unaccounted**, saying in the same breath that
    failure identity is aggregate-only and why.

    The gap is not fixable here: `scripts/wp7_convert_ct.py` is the first entry
    of the 3D `PIPELINE_SOURCES`, and its digest must stay `441b6910…` until
    `closeout`'s sidecar is written or `assert_uniform_conversion` will reject
    the union. It is recorded for the window's close instead.
    """
    path = rowset_path(out_dir, tag)
    if not path.exists():
        raise SystemExit(f"{path.name} does not exist: tag {tag!r} was never opened")
    payload = json.loads(path.read_text())
    declared = set(payload["reconstruction_ids"])

    journal = out_dir / f"ctrate_convert_rows_{tag}.jsonl"
    converted = set()
    if journal.exists():
        for line in journal.read_text().splitlines():
            if line:
                converted.add(str(json.loads(line).get("reconstruction_id", "")))

    report_path = out_dir / f"wp7_convert_report_{tag}.json"
    report = json.loads(report_path.read_text()) if report_path.exists() else {}
    failures = int(report.get("failures", 0))
    classes = report.get("failure_classes", [])

    unexpected = converted - declared
    unaccounted = len(declared) - len(converted & declared) - failures

    print(f"tag {tag!r}: {len(declared):,} rows declared at {payload['opened']}")
    print(f"  converted                 {len(converted & declared):>7,}")
    print(f"  failed (report aggregate) {failures:>7,}  classes: {classes or '[]'}")
    print(f"  unaccounted               {unaccounted:>7,}")
    print(f"  journalled but undeclared {len(unexpected):>7,}")
    if not report_path.exists():
        print("  NOTE: no run report yet, so the failure count is 'not yet due',")
        print("        not zero -- unaccounted above is therefore unreadable.")

    # Per-row failure identity, recovered rather than recorded. The converter
    # never journals a failed row, so nothing names them -- but a *frozen*
    # membership closes the arithmetic: every declared row is converted or
    # failed, and nothing else. So when the count reconciles exactly, the failed
    # set is the difference, and quarantine can be per-row after all. This is
    # what freezing the membership buys, and it stops buying it the moment
    # `unaccounted` is non-zero, because then the difference mixes two states.
    missing = sorted(declared - converted)
    if report_path.exists() and unaccounted == 0 and failures:
        identified = out_dir / f"ctrate_{tag}_failed_ids.json"
        identified.write_text(
            json.dumps(
                {
                    "tag": tag,
                    "derived": "declared - journalled, valid because unaccounted == 0",
                    "count": len(missing),
                    "reconstruction_ids": missing,
                },
                indent=2,
            )
        )
        print(f"  failed rows identified by difference -> {identified.name}")
    elif unaccounted:
        print(
            "  NOTE: failure identity is NOT recoverable while unaccounted != 0 --\n"
            "        the difference mixes failed rows with never-attempted ones,\n"
            "        which is the merge §8.3.2 forbids. Resolve unaccounted first."
        )
    print(
        "  NOTE: the converter does not journal failed rows (it returns before "
        "the\n        write) and the report keeps only a count and class names. "
        "Identity is\n        therefore derived, not recorded; recording it "
        "edits a digested file and\n        must wait until the freeze window "
        "closes."
    )
    actual = module.PIPELINE_CODE_SHA256
    same = actual == payload["pipeline_code_sha256"]
    print(f"  pipeline_code_sha256 unchanged since open: {same}")
    if not same:
        print(f"    opened under {payload['pipeline_code_sha256']}")
        print(f"    now          {actual}")
    bad = unaccounted != 0 or unexpected or not same or not report_path.exists()
    print("VERDICT:", "clean" if not bad else "NOT CLEAN")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--open", action="store_true")
    group.add_argument("--verify", action="store_true")
    parser.add_argument("--tag", default=TAG)
    parser.add_argument("--out-dir", type=pathlib.Path, default=JOURNALS)
    args = parser.parse_args()
    module = converter()
    if args.open:
        return do_open(args.out_dir, args.tag, module)
    return do_verify(args.out_dir, args.tag, module)


if __name__ == "__main__":
    raise SystemExit(main())
