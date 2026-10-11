#!/usr/bin/env python3
"""WP-7's 2D half: build the MIMIC cache from a spec, not from a habit.

Until 2026-09-08 the 3D and 2D halves of the same manifest were not comparable
records. 3D carried `processed_path`, `processed_checksum`, `preprocessing_id`,
a `pipeline_code_sha256` over the code that decides the bytes, and four QC
columns. 2D carried none of them: preprocessing happened inside the training
loop, so the tensors a run trained on could not be reproduced from the record.
This script and `preprocessing/mimic_2d_v1.yaml` are that half. The speed-up is
the secondary reason; the record is the deliverable.

Three properties are worth stating because they are what make it a record
rather than a copy:

* **The spec decides the bytes.** Every geometric and intensity parameter is
  read from the YAML, and the YAML's bytes are an operand of
  `pipeline_code_sha256`. Editing the spec moves the digest and obliges a
  rebuild, which is the intended cost -- the 3D side learned that lesson the
  expensive way when a repair to a "measurement-only" module moved the digest.
* **The cache is transparent or it is nothing.** Both the builder and
  `Radiograph2DLoader` reach the pixels through the same `letterbox_uint8`
  (the loader via `decode_radiograph_uint8`, which is a thin wrapper over it),
  and `tests/core/test_manifest_dataset.py::TestRadiographCacheSeam` asserts the
  cached path and the JPEG path return bit-identical tensors. A cache that is
  *almost* right changes every 2D tensor in the benchmark silently.
* **The pool comes from the code that defines it**, `rows_from_records`, never
  from a row count taken off the CSV (brief §3 law 12, fifth instance).

The QC statistics go to a **sidecar keyed by row identity**, not to new manifest
columns: the column set closes at the WP-7 re-freeze, and the sidecar route
costs no digest and no re-freeze (brief §7.1 amendment, freeze report §22).

Usage:
    python3 scripts/wp7_build_2d_cache.py --tag first [--limit 64] [--dry-run]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from remcil.data.manifest_dataset import (  # noqa: E402
    assert_pad_is_pad,
    letterbox_uint8,
    rows_from_records,
)
from remcil.data.manifest_schema import sidecar_row_key  # noqa: E402

SPEC_PATH = ROOT / "preprocessing/mimic_2d_v1.yaml"
MANIFESTS = Path("@LICENSED_ROOT@/CIL/data/benchmark_v0.1.0/manifests")
#: 18 placeholder names: counting rows does not need the ontology, only a list
#: as long as the encoded label vectors.
CLASSES = [f"c{i}" for i in range(18)]

PIPELINE_SOURCES = (
    Path(__file__).resolve(),
    ROOT / "src/remcil/data/manifest_dataset.py",
    SPEC_PATH,
)


def pipeline_code_sha256() -> str:
    digest = hashlib.sha256()
    for source in PIPELINE_SOURCES:
        digest.update(source.read_bytes())
    return digest.hexdigest()


def load_spec() -> dict:
    spec = yaml.safe_load(SPEC_PATH.read_text())
    method = spec["geometry"]["method"]
    if method == "UNDECIDED":
        raise SystemExit(
            "preprocessing/mimic_2d_v1.yaml still says geometry.method: UNDECIDED.\n"
            "The three candidates and their measured costs are in the file. Building\n"
            "the cache under a guess would put 73,150 tensors and their checksums into\n"
            "the single WP-7 backfill, and changing the geometry afterwards would cost\n"
            "a second re-freeze -- which is exactly what building the spec first was\n"
            "meant to prevent."
        )
    if method not in ("squash", "short_side_crop", "pad_square"):
        raise SystemExit(f"unknown geometry.method {method!r}")
    return spec


def open_freeze_window(out_dir: Path, tag: str, digest: str) -> Path:
    """Declare the window in which `PIPELINE_SOURCES` may not be edited.

    The digest covers the source that decides the bytes, so a docstring edit
    moves it while changing no tensor. During a 73,150-image build that would
    leave everything written before the edit stamped with a digest that no
    longer exists -- and `assert_uniform_conversion` only notices at backfill,
    an hour later. The window is written down here so it is a declaration and
    not a memory, and :func:`assert_window_intact` is what makes it a guard.
    """
    lock = out_dir / f"mimic_2d_build_lock_{tag}.json"
    if lock.exists():
        previous = json.loads(lock.read_text())
        if previous["pipeline_code_sha256"] != digest:
            raise SystemExit(
                f"tag {tag!r} was started under pipeline_code_sha256 "
                f"{previous['pipeline_code_sha256'][:16]}… at "
                f"{previous['opened']}, and the sources now digest to "
                f"{digest[:16]}…. Resuming would mix two digests in one tag. "
                "Either restore the sources, or start a new tag and rebuild."
            )
        return lock
    lock.write_text(
        json.dumps(
            {
                "tag": tag,
                "pipeline_code_sha256": digest,
                "opened": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "sources": [str(p.relative_to(ROOT)) for p in PIPELINE_SOURCES],
                "rule": (
                    "None of `sources` may be edited while this file exists and "
                    "the build is unfinished -- comments and docstrings included. "
                    "A required change closes the window and restarts the build."
                ),
            },
            indent=2,
        )
    )
    return lock


def assert_window_intact(lock: Path) -> None:
    """Refuse to record a build whose sources moved under it."""
    declared = json.loads(lock.read_text())["pipeline_code_sha256"]
    actual = pipeline_code_sha256()
    if actual != declared:
        raise SystemExit(
            f"the freeze window was violated: the build opened under "
            f"{declared[:16]}… and the sources now digest to {actual[:16]}…. "
            "The tensors written under this tag are stamped with a digest that "
            "no longer describes the code that made them; nothing is written to "
            "the sidecar. Restore the sources, or delete the cache for this tag "
            "and rebuild."
        )


def cache_path(cache_dir: Path, dicom_id: str) -> Path:
    """Two levels of fan-out, mirroring the 3D cache."""
    digest = hashlib.sha256(dicom_id.encode()).hexdigest()
    return cache_dir / digest[:2] / digest[2:4] / f"{dicom_id}.npy"


def geometry(image, method: str, size: int, pad_value: int):
    """The one place the three candidates differ. Returns (uint8 array, pads).

    ``pads`` is ``(left, top, right, bottom)`` in the output frame, and is
    ``(0, 0, 0, 0)`` for the two candidates that produce no border. Only
    ``pad_square`` was ruled (freeze report §28.1); the other two stay
    implemented because the comparison in the spec has to remain reproducible
    from the code that made it, not only from the numbers it printed.
    """
    import numpy as np
    from PIL import Image, ImageOps

    if method == "squash":
        out = image.resize((size, size), Image.BILINEAR)
    elif method == "short_side_crop":
        out = ImageOps.fit(image, (size, size), Image.BILINEAR, centering=(0.5, 0.5))
    else:
        box = letterbox_uint8(image, size, pad_value)
        return box.array, (box.pad_left, box.pad_top, box.pad_right, box.pad_bottom)
    array = np.frombuffer(out.tobytes(), dtype=np.uint8).reshape(size, size).copy()
    return array, (0, 0, 0, 0)


def convert_one(source: Path, destination: Path, spec: dict) -> dict:
    """Decode one radiograph, measure it, write it. Returns a sidecar row."""
    from PIL import Image

    started = time.perf_counter()
    size = int(spec["geometry"]["target"][0])
    method = spec["geometry"]["method"]

    with Image.open(source) as handle:
        width, height = handle.size
        image = handle.convert("L")
        if image.mode != "L":
            raise ValueError(f"decoded mode is {image.mode!r}, expected 'L'")
        pad_value = int(spec["geometry"]["pad_value"])
        array, pads = geometry(image, method, size, pad_value)
    pad_pixels = assert_pad_is_pad(array, pads, pad_value)

    if array.dtype != np.uint8:
        raise ValueError(f"decoded dtype is {array.dtype}, expected uint8")
    if array.shape != (size, size):
        raise ValueError(f"decoded shape is {array.shape}, expected {(size, size)}")

    p01, p50, p99 = (int(v) for v in np.percentile(array, (1, 50, 99)))
    saturated = float(np.mean((array == 0) | (array == 255)))

    destination.parent.mkdir(parents=True, exist_ok=True)
    scratch = destination.with_name(f"{destination.name}.{os.getpid()}.part")
    # Write through an open handle, not by path: ``np.save`` appends ".npy" to
    # any path that does not already end in it, so ``np.save("x.npy.part", a)``
    # silently writes "x.npy.part.npy" and the atomic rename then renames a file
    # that is not there. `wp7_convert_ct.py:147` already carried this comment;
    # this script was written afterwards and walked into it anyway, and the
    # eight-image smoke batch is what caught it (freeze report §20.1).
    with scratch.open("wb") as handle:
        np.save(handle, array, allow_pickle=False)
    payload = scratch.read_bytes()
    scratch.replace(destination)

    return {
        "source_width": width,
        "source_height": height,
        "source_aspect": round(width / height, 6),
        # The four border widths in the output frame. They are exactly derivable
        # from the two above, and are written down anyway so that the
        # pre-registered border-shortcut analysis (§28.3, addendum 2) is a
        # lookup and not a re-derivation -- the same reason DM-007 R1 records
        # the CT intercepts it could have recomputed.
        "pad_left": pads[0],
        "pad_top": pads[1],
        "pad_right": pads[2],
        "pad_bottom": pads[3],
        "pad_pixels": pad_pixels,
        "pad_fraction": round(pad_pixels / (size * size), 6),
        "zero_border": int(pad_pixels == 0),
        "decoded_p01": p01,
        "decoded_p50": p50,
        "decoded_p99": p99,
        "saturated_fraction": round(saturated, 6),
        # The one pre-registered verdict, absolute and thresholdless. Evaluated
        # on every row and reported even when its count is zero (brief §8.3.8).
        "image_verdict": "degenerate_image" if p01 == p99 else "pass",
        "processed_checksum": hashlib.sha256(payload).hexdigest(),
        "seconds": round(time.perf_counter() - started, 4),
    }


def _worker(task):
    dicom_id, key, cohort, source, destination, spec = task
    record = {"dicom_id": dicom_id, "row_key": key, "cohort": cohort}
    if not Path(source).is_file():
        # `file_absent` is a statement about the *corpus* -- risk 3's unreadable
        # rows, quarantined as data loss. It is decided here, before any of our
        # own code can raise `FileNotFoundError`, so that a defect in the builder
        # can never borrow the name and be read as missing data (brief §3 law 16:
        # a name has to mean the quantity it names). The eight-image smoke batch
        # of 2026-09-08 21:17 reported eight `file_absent` rows for eight files
        # that were all present; the cause was ours.
        record.update({"_failed": True, "reason": "file_absent"})
        record["_destination"] = destination
        return record
    try:
        record.update(convert_one(Path(source), Path(destination), spec))
    except FileNotFoundError as error:
        record.update({"_failed": True, "reason": "write_failure", "error": str(error)})
    except Exception as error:  # noqa: BLE001 - one image never stops the batch
        record.update(
            {"_failed": True, "reason": "decode_failure", "error": str(error)}
        )
    record["_destination"] = destination
    return record


def included_rows() -> list[tuple[str, str, str, str]]:
    """(dicom_id, row_key, cohort, raw_path) for the included union, deduplicated."""
    spec = yaml.safe_load(SPEC_PATH.read_text())
    seen: dict[str, tuple[str, str, str, str]] = {}
    for name in spec["source"]["applies_to_manifests"]:
        with (MANIFESTS / f"{name}.csv").open(newline="") as handle:
            records = list(csv.DictReader(handle))
        included = {r.dicom_id for r in rows_from_records(records, CLASSES)}
        for record in records:
            dicom_id = str(record["dicom_id"])
            if dicom_id not in included or dicom_id in seen:
                continue
            seen[dicom_id] = (
                dicom_id,
                sidecar_row_key(record),
                name,
                str(record["raw_path"]),
            )
    return list(seen.values())


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0, help="0 = the whole union")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("@WORKSPACE@/MD-MCIL/audit_workspace/wp7"),
    )
    args = parser.parse_args()

    spec = load_spec()
    cache_dir = Path(spec["cache"]["root"])
    media_root = Path(spec["source"]["root"])
    digest = pipeline_code_sha256()
    rows = included_rows()
    if args.limit:
        rows = rows[: args.limit]
    print(f"spec {spec['preprocessing_id']}  geometry {spec['geometry']['method']}")
    print(f"pipeline_code_sha256 {digest}")
    print(f"included union: {len(rows)} images")
    if args.dry_run:
        return 0

    tasks = []
    skipped = 0
    for dicom_id, key, cohort, raw_path in rows:
        destination = cache_path(cache_dir, dicom_id)
        if destination.exists():
            skipped += 1
            continue
        tasks.append(
            (dicom_id, key, cohort, str(media_root / raw_path), str(destination), spec)
        )
    print(f"to convert {len(tasks)}, already cached {skipped}")

    journal_path = args.out_dir / f"mimic_convert_rows_{args.tag}.jsonl"
    args.out_dir.mkdir(parents=True, exist_ok=True)
    lock = open_freeze_window(args.out_dir, args.tag, digest)
    print(f"freeze window open: {lock.name}")
    journal = journal_path.open("a")
    written: list[dict] = []
    failures: list[dict] = []

    def collect(record: dict, index: int) -> None:
        destination = Path(record.pop("_destination"))
        if record.pop("_failed", False):
            failures.append(record)
        else:
            record["processed_path"] = str(destination.relative_to(cache_dir))
            record["preprocessing_id"] = spec["preprocessing_id"]
            record["pipeline_code_sha256"] = digest
            written.append(record)
        journal.write(json.dumps(record) + "\n")
        journal.flush()
        if index % 500 == 0:
            print(f"[2d] {index}/{len(tasks)}", flush=True)

    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(_worker, task) for task in tasks]
            for index, future in enumerate(as_completed(futures), 1):
                collect(future.result(), index)
    else:
        for index, task in enumerate(tasks, 1):
            collect(_worker(task), index)
    journal.close()

    # Before anything is recorded, not after: a sidecar written under a moved
    # digest is the artefact that would ride the single WP-7 backfill.
    assert_window_intact(lock)

    sidecar = args.out_dir / f"mimic_processed_sidecar_{args.tag}.csv"
    with sidecar.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "dicom_id",
                "processed_path",
                "processed_checksum",
                "preprocessing_id",
                "pipeline_code_sha256",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(written)

    qc = args.out_dir / f"mimic_qc_sidecar_{args.tag}.csv"
    with qc.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["row_key"] + list(spec["qc_sidecar"]["columns"]),
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(written)

    degenerate = sum(1 for r in written if r["image_verdict"] == "degenerate_image")
    print(f"\nconverted {len(written)}  failed {len(failures)}")
    print(f"degenerate_image: {degenerate}")  # reported even when zero (§8.3.8)
    for reason in sorted({r["reason"] for r in failures}):
        print(f"  {reason}: {sum(1 for r in failures if r['reason'] == reason)}")
    print(f"sidecar {sidecar.name}  qc {qc.name}  journal {journal_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
