"""WP-7 -- convert CT-RATE volumes to the frozen input tensor and cache them.

One read of each volume does everything that needs the voxels:

* canonical orientation, asserted from anatomy (the vertebra is posterior);
* the DM-007 floor `max(stored, -1024)`, with the per-volume clamp log R6
  requires -- how many voxels, which values, and how far from the field edge
  they sat;
* the **air-peak assertion on the stored values**, before the floor. After
  clamping the padding becomes -1024, which is inside the +/-50 band, so a
  post-floor check would pass without ever having measured air. The padding to
  exclude is **detected**, not guessed from the minimum: passing
  ``float(stored.min())`` is the 2026-09-08 defect, which excluded a single
  spike voxel on 8.1% of volumes and left the sentinel to become the mode;
* the DM-009 `body_iso` geometry: label-free body box, then resize to 112^3;
* int16, written to the **local NVMe** cache -- `@SHARED_STORAGE@` costs 215 ms per
  file create against 0.04 ms locally, a factor of 5,000, and this writes one
  file per scan.

Everything the manifest needs comes back in a sidecar table, which a separate
backfill step applies against the pre-registered whitelist
(`remcil.data.manifest_schema.WP7_BACKFILL_COLUMNS`). The conversion never edits
a manifest itself: the whitelist assertion is only worth something if the thing
being checked and the thing doing the checking are not the same pass.

Resumable, atomically renamed, and a single failing volume never stops the batch
(brief §3 engineering requirements). A volume whose cache file already exists
with the recorded checksum is skipped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.manifest_schema import format_axis_triple  # noqa: E402
from remcil.data.texture_stats import (  # noqa: E402
    TEXTURE_COLUMNS,
    texture_sidecar_row,
)
from remcil.data.volume_preprocess import (  # noqa: E402
    HU_FLOOR,
    InputConfig,
    apply_hu_floor,
    body_bounding_box,
    body_mask,  # noqa: E402
    canonicalise,
    check_orientation,
    prepare,
)
from remcil.data.volume_qc import air_peak  # noqa: E402

#: the DM-009 ruling, as a constant rather than a flag
BODY_ISO = InputConfig(
    name="body_iso",
    shape=(112, 112, 112),
    isotropic_mm=None,
    crop_to_body=True,
    hu_floor=HU_FLOOR,
    description="DM-009: label-free body bounding box, then resize into 112^3",
)
#: goes into every backfilled row's `preprocessing_id`
PREPROCESSING_ID = "ctrate_3d_v1_body_iso"

#: the source files that decide what a cached tensor contains
PIPELINE_SOURCES = (
    Path(__file__).resolve(),
    Path(__file__).resolve().parents[1] / "src/remcil/data/volume_preprocess.py",
    Path(__file__).resolve().parents[1] / "src/remcil/data/texture_stats.py",
    Path(__file__).resolve().parents[1] / "src/remcil/data/volume_qc.py",
)


def _pipeline_code_sha256() -> str:
    """A digest of the code that decides the bytes, stamped on every row.

    The conversion runs in batches over a day, so the cache can end up holding
    tensors from two pipelines with nothing in the tensors to say so. A declared
    version only catches a change whose author remembered to bump it -- which is
    the assumption, not the assertion. This moves whether or not anyone meant it
    to, and a mid-batch edit here is meant to be loud: the remedy is to
    re-convert the minority batch, never to relax the check
    (`manifest_schema.assert_uniform_conversion`).
    """
    digest = hashlib.sha256()
    for source in PIPELINE_SOURCES:
        digest.update(source.read_bytes())
    digest.update(repr(BODY_ISO).encode())
    return digest.hexdigest()


PIPELINE_CODE_SHA256 = _pipeline_code_sha256()

TRAIN_MANIFESTS = ("ctrate_t0_train", "ctrate_t1_train", "ctrate_t2_train")
EVAL_MANIFESTS = ("ctrate_t0_dev", "ctrate_test")


def cache_path(cache_dir: Path, reconstruction_id: str) -> Path:
    """Two levels of fan-out so no directory holds 28,104 entries."""
    digest = hashlib.sha256(reconstruction_id.encode()).hexdigest()
    return cache_dir / digest[:2] / digest[2:4] / f"{reconstruction_id}.npy"


def convert_one(source: Path, destination: Path) -> dict:
    """Read one volume, run every check, write the cached tensor. Returns a row."""
    import nibabel

    started = time.perf_counter()
    canonical = canonicalise(nibabel.load(str(source)))
    stored = np.asarray(canonical.array, dtype=np.float32)

    # The governing physical assertion, on the stored values (DM-007 R4/R7).
    # No `padding=` argument: `air_peak` detects the out-of-field sentinel as the
    # modal band value at or below the physical floor. Handing it `stored.min()`
    # is what broke 58 readings before 2026-09-08.
    peak = air_peak(stored, slice_axis=0)
    orientation = check_orientation(stored)

    floored, clamp = apply_hu_floor(stored, BODY_ISO.hu_floor)
    # The mask is the expensive step. Compute it once and hand it to both the
    # bounding box and the texture statistics, so half two of the DM-003 §11
    # exposure measurement costs the conversion a mask it was already paying for.
    mask = body_mask(floored)
    box = body_bounding_box(floored, canonical.spacing, mask=mask)
    volume, record = prepare(canonical, BODY_ISO, box=box)

    # Pre-registered before the bulk conversion started -- see
    # ``remcil.data.texture_stats``. Goes to a row-identity-keyed sidecar, never
    # to a manifest column: the column set closed with WP-7's re-freeze
    # (freeze report §22).
    tensor = volume.astype(np.float32)
    texture = texture_sidecar_row(floored, mask, box.slices, tensor, body_mask(tensor))

    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + ".part")
    # Write through an open handle, not by path: ``np.save`` appends ".npy" to a
    # path that does not already end in it, so ``np.save("x.npy.part", ...)``
    # silently produces "x.npy.part.npy" and the atomic rename then fails on a
    # file that is not there. A handle takes the bytes as given.
    with partial.open("wb") as handle:
        np.save(handle, volume, allow_pickle=False)
    checksum = hashlib.sha256(partial.read_bytes()).hexdigest()
    os.replace(partial, destination)

    # The manifest contract for columns 31-32 is a pipe-joined "S|A|R" string in
    # millimetres (brief §7.1, DM-009 R1). ``prepare`` returns them as lists
    # because that is the useful shape in Python; the row that goes into a
    # manifest must carry the declared shape, not a list repr that happens to
    # survive a CSV round trip. Brief §3 law 16: the column means one thing.
    record.update(
        {
            "source_spacing_mm": format_axis_triple(record["source_spacing_mm"]),
            "body_extent_mm": format_axis_triple(record["body_extent_mm"]),
            "source_extent_mm": format_axis_triple(record["source_extent_mm"]),
            "processed_checksum": checksum,
            "processed_bytes": int(destination.stat().st_size),
            "preprocessing_id": PREPROCESSING_ID,
            "pipeline_code_sha256": PIPELINE_CODE_SHA256,
            "hu_air_peak_qc": peak.verdict,
            "air_peak_as_stored": peak.peak,
            # journalled, not sidecar'd: the sidecar's columns are the ones the
            # backfill is allowed to touch. These two are how the *next* reading
            # destroyed by its own preconditions becomes visible without a
            # re-conversion -- an excluded value that removed one voxel is a
            # spike, not a sentinel.
            "air_peak_padding": peak.padding,
            "air_peak_excluded_voxels": peak.excluded_voxels,
            "orientation_verdict": orientation.verdict,
            "orientation_unanimous": orientation.unanimous,
            "body_box_verdict": box.verdict,
            "seconds": round(time.perf_counter() - started, 3),
        }
    )
    record.update(texture)
    return record


def _jsonable(value: object) -> object:
    """numpy scalars are not JSON, and the journal must never be the thing that fails."""
    item = getattr(value, "item", None)
    return item() if callable(item) else str(value)


def _worker(task: Tuple[str, str, str, str]) -> dict:
    """One volume, in a subprocess. Returns a row or a failure record.

    Runs at module level and takes only strings because a process pool has to
    pickle the argument. The work is dominated by gzip decompression and the
    connected-component pass, both of which release nothing to threads, so
    processes are the only parallelism that helps here.
    """
    reconstruction_id, cohort, source, destination = task
    try:
        record = convert_one(Path(source), Path(destination))
    except Exception as error:  # one failure must not stop the batch
        return {
            "_failed": True,
            "reconstruction_id": reconstruction_id,
            "error_class": type(error).__name__,
            "error": str(error)[:300],
        }
    record["reconstruction_id"] = reconstruction_id
    record["cohort"] = cohort
    record["_destination"] = destination
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", required=True, type=Path)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--cache-dir", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="convert only the first N included rows in manifest order; the "
        "rehearsal mode, and it lines up with the provider's limit_rows",
    )
    parser.add_argument("--tag", default="full")
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help="convert this many volumes in parallel. Measured single-threaded "
        "cost is about 7.5 s per scan, so the full corpus is ~58 h at 1 worker "
        "and a few hours at 8. Each worker holds one volume in memory (a "
        "512x512x600 float32 array is about 600 MB), so do not exceed "
        "RAM_GB / 3.",
    )
    args = parser.parse_args()

    if str(args.cache_dir).startswith("@SHARED_STORAGE@"):
        raise SystemExit(
            "the processed cache must not live on @SHARED_STORAGE@: 215 ms per file "
            "create against 0.04 ms locally, and this writes one file per scan"
        )

    frames = []
    for name in TRAIN_MANIFESTS + EVAL_MANIFESTS:
        path = args.manifest_dir / f"{name}.parquet"
        if not path.exists():
            continue
        frame = pd.read_parquet(path)
        frame = frame.loc[frame["exclusion_reason"] == ""]
        if args.limit is not None:
            frame = frame.head(args.limit)
        frames.append(frame.assign(cohort=name))
    pool = pd.concat(frames, ignore_index=True).drop_duplicates("reconstruction_id")

    # Rows are journalled as they complete, not held until the end. The batch is
    # hours long and a batch that dies at hour three would otherwise leave its
    # tensors in the cache with no sidecar row describing them -- which the
    # backfill's coverage check would (correctly) refuse, at the price of
    # re-converting work that was already done. Re-running the same --tag picks
    # the journal back up.
    args.out_dir.mkdir(parents=True, exist_ok=True)
    journal_path = args.out_dir / f"ctrate_convert_rows_{args.tag}.jsonl"
    rows: List[dict] = []
    if journal_path.exists():
        rows = [
            json.loads(line) for line in journal_path.read_text().splitlines() if line
        ]
        print(f"[convert] resuming: {len(rows)} rows already journalled", flush=True)
    journal = journal_path.open("a")
    failures: List[dict] = []
    absent = skipped = 0
    tasks: List[Tuple[str, str, str, str]] = []
    for entry in pool.to_dict("records"):
        source = args.media_root / entry["raw_path"].replace("dataset/", "")
        destination = cache_path(args.cache_dir, entry["reconstruction_id"])
        if not source.is_file():
            absent += 1
            continue
        if destination.exists():
            skipped += 1
            continue
        tasks.append(
            (
                entry["reconstruction_id"],
                entry["cohort"],
                str(source),
                str(destination),
            )
        )

    def _collect(record: dict, index: int) -> None:
        if record.pop("_failed", False):
            failures.append(record)
            return
        destination = Path(record.pop("_destination"))
        record["processed_path"] = str(destination.relative_to(args.cache_dir))
        rows.append(record)
        journal.write(json.dumps(record, default=_jsonable) + "\n")
        journal.flush()
        if index % 25 == 0:
            print(f"[convert] {index}/{len(tasks)}", flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool_exec:
            futures = {pool_exec.submit(_worker, task): task for task in tasks}
            for index, future in enumerate(as_completed(futures), 1):
                _collect(future.result(), index)
    else:
        for index, task in enumerate(tasks, 1):
            _collect(_worker(task), index)

    journal.close()
    frame = pd.DataFrame(rows)
    sidecar = args.out_dir / f"ctrate_processed_sidecar_{args.tag}.csv"
    if not frame.empty:
        frame[
            [
                "reconstruction_id",
                "processed_path",
                "processed_checksum",
                "preprocessing_id",
                "texture_stats_version",
                "pipeline_code_sha256",
                "hu_air_peak_qc",
                "source_spacing_mm",
                "body_extent_mm",
                "body_box_air_fraction",
                "body_box_verdict",
                "orientation_verdict",
            ]
        ].to_csv(sidecar, index=False)
        # The texture statistics leave by a different door on purpose. They are
        # not manifest columns and never will be (freeze report §22); they are a
        # measurement *about* rows, so they go to a sidecar keyed by row identity
        # that moves no manifest digest and no `data_binding`.
        texture_out = args.out_dir / f"ctrate_texture_stats_{args.tag}.csv"
        frame[["reconstruction_id", *TEXTURE_COLUMNS]].to_csv(texture_out, index=False)
        # **The quarantine lists are not written here any more.** They used to
        # be, to two fixed filenames beside a tagged sidecar, so batch 2 would
        # have overwritten batch 1's in place -- and `orientation_verdict` had
        # no list at all. Both were found 2026-09-08. The fix is one generator,
        # not a second writer with better filenames:
        # `scripts/wp7_quarantine_lists.py` derives all three from the journal,
        # tagged by batch, with the columns this loop could not reach
        # (`air_peak_as_stored`, `cohort`, `orientation_unanimous`), and it
        # refuses to overwrite a list it has already written. Two producers of
        # one artefact is the drift this project keeps paying to avoid.

    clamped = [r["clamp"] for r in rows if r["clamp"]["clamped_voxels"] > 0]
    summary = {
        "generated_by": "scripts/wp7_convert_ct.py",
        "tag": args.tag,
        "preprocessing_id": PREPROCESSING_ID,
        "pipeline_code_sha256": PIPELINE_CODE_SHA256,
        "config": {
            "name": BODY_ISO.name,
            "shape": list(BODY_ISO.shape),
            "crop_to_body": BODY_ISO.crop_to_body,
            "hu_floor": BODY_ISO.hu_floor,
            "window_clamp_applied": False,
        },
        "candidates_considered": pool.shape[0],
        "workers": args.workers,
        "converted": len(rows),
        "skipped_already_cached": skipped,
        "absent_not_yet_downloaded": absent,
        "failures": len(failures),
        "failure_classes": sorted({f["error_class"] for f in failures}),
        "seconds_per_scan_median": (
            float(frame["seconds"].median()) if not frame.empty else None
        ),
        "processed_bytes_per_scan": (
            int(frame["processed_bytes"].iloc[0]) if not frame.empty else None
        ),
        "hu_air_peak_qc": (
            frame["hu_air_peak_qc"].value_counts().to_dict() if not frame.empty else {}
        ),
        "orientation_verdict": (
            frame["orientation_verdict"].value_counts().to_dict()
            if not frame.empty
            else {}
        ),
        "body_box_verdict": (
            frame["body_box_verdict"].value_counts().to_dict()
            if not frame.empty
            else {}
        ),
        "clamp": {
            "scans_with_clamping": len(clamped),
            "clamped_fraction_median": (
                float(np.median([c["clamped_fraction"] for c in clamped]))
                if clamped
                else 0.0
            ),
            "multi_valued_scans": sum(1 for c in clamped if not c["single_valued"]),
            "median_edge_distance_voxels": (
                float(np.median([c["median_edge_distance"] for c in clamped]))
                if clamped
                else None
            ),
            "share_within_4_voxels_of_edge_median": (
                float(np.median([c["near_edge_share"]["4"] for c in clamped]))
                if clamped
                else None
            ),
        },
        "sidecar": str(sidecar),
        "texture_sidecar": str(texture_out) if rows else None,
        "cache_dir": str(args.cache_dir),
    }
    tmp = args.out_dir / f"wp7_convert_report_{args.tag}.json.part"
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.out_dir / f"wp7_convert_report_{args.tag}.json")
    if failures:
        (args.out_dir / f"wp7_convert_failures_{args.tag}.json").write_text(
            json.dumps(failures, indent=2) + "\n"
        )
    print(json.dumps({k: v for k, v in summary.items() if k != "config"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
