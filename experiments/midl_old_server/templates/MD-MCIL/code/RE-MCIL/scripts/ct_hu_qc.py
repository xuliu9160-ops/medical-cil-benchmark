"""The mandated CT intensity acceptance check (DM-007 R4), run on real volumes.

Every chest CT contains air, and air is -1000 HU by definition of the
Hounsfield scale. So a correctly scaled chest volume must have an air peak
within a tight tolerance of -1000, and a volume that was not scaled -- or was
scaled twice -- cannot. This is the cheapest physical validation available and
it is the one check that distinguishes "the conversion finished" from "the
voxel values mean what we think" (brief §3 law 10).

Two things have to be separated, and conflating them is what made the
metadata-only reading of DM-007 ambiguous:

* the **out-of-field padding value**, which is the int16 floor the vendor writes
  outside the reconstruction circle. It is not air and it is not tissue; it is
  "no data", and it is manufacturer-dependent.
* the **air peak**, which is real air inside the field of view.

The padding value is the *mode* of the whole volume, so a naive mode-based check
would measure the padding and learn nothing. This script excludes the padding
explicitly and then measures the air peak in a peripheral band of each axial
slice, where a chest CT is free air.

Reports counts, statistics and per-reconstruction pass/fail. No voxel and no
identifier is emitted; failures are counted and summarised.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path
from typing import Optional

import nibabel
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.reconstruction import parse_volume_name  # noqa: E402

AIR_HU = -1000.0
TOLERANCE = 50.0
#: fraction of each axial edge treated as peripheral (free air) band
BAND = 0.12


def air_peak(volume: np.ndarray, padding: Optional[int]) -> dict:
    """Air-peak statistics from the peripheral band of the central slices.

    Central slices only: the first and last slices of a chest CT often clip the
    apex or the diaphragm, where the peripheral band is not free air.
    """
    depth = volume.shape[2]
    lo, hi = int(depth * 0.25), max(int(depth * 0.75), int(depth * 0.25) + 1)
    block = volume[:, :, lo:hi]
    rows, cols = block.shape[0], block.shape[1]
    band_r, band_c = max(int(rows * BAND), 1), max(int(cols * BAND), 1)
    frame = np.concatenate(
        [
            block[:band_r, :, :].ravel(),
            block[-band_r:, :, :].ravel(),
            block[:, :band_c, :].ravel(),
            block[:, -band_c:, :].ravel(),
        ]
    )
    if padding is not None:
        frame = frame[frame != padding]
    if frame.size == 0:
        return {"air_peak": None, "reason": "peripheral band is entirely padding"}
    shift = int(frame.min())
    counts = np.bincount((frame - shift).astype(np.int64))
    peak = int(counts.argmax()) + shift
    return {
        "air_peak": peak,
        "band_voxels": int(frame.size),
        "band_median": float(np.median(frame)),
    }


def inspect(path: Path, csv_intercept: Optional[float]) -> dict:
    image = nibabel.load(str(path))
    header = image.header
    volume = np.asanyarray(image.dataobj)
    stored_min = int(volume.min())
    stored_max = int(volume.max())
    padding = stored_min
    stats = air_peak(volume, padding)
    peak = stats.get("air_peak")
    result = {
        "reconstruction": path.name.replace(".nii.gz", ""),
        "dtype": str(volume.dtype),
        "shape": list(volume.shape),
        "stored_min": stored_min,
        "stored_max": stored_max,
        "scl_slope_is_nan": bool(np.isnan(float(header["scl_slope"]))),
        "scl_inter_is_nan": bool(np.isnan(float(header["scl_inter"]))),
        "csv_rescale_intercept": csv_intercept,
        "padding_equals_csv_intercept": (
            csv_intercept is not None and float(stored_min) == float(csv_intercept)
        ),
        **stats,
    }
    if peak is None:
        result["verdict_as_stored"] = "UNDEFINED"
        result["verdict_if_intercept_applied"] = "UNDEFINED"
        return result
    result["verdict_as_stored"] = "PASS" if abs(peak - AIR_HU) <= TOLERANCE else "FAIL"
    if csv_intercept is not None:
        shifted = peak + float(csv_intercept)
        result["air_peak_if_intercept_applied"] = shifted
        result["verdict_if_intercept_applied"] = (
            "PASS" if abs(shifted - AIR_HU) <= TOLERANCE else "FAIL"
        )
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--media-root", required=True, type=Path)
    parser.add_argument("--intercepts", required=True, type=Path)
    parser.add_argument("--sample", type=int, default=120)
    parser.add_argument("--seed", type=int, default=2027)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    table = {
        str(key): float(value)
        for key, value in json.loads(args.intercepts.read_text()).items()
    }
    files = sorted(args.media_root.glob("*_fixed/*/*/*.nii.gz"))
    if not files:
        raise SystemExit(f"no volumes under {args.media_root}")

    # Stratify by CSV intercept group so both manufacturers are represented
    # even while the download is only part-way through.
    groups: dict[float, list[Path]] = {}
    for path in files:
        recon = path.name.replace(".nii.gz", "")
        groups.setdefault(table.get(recon, float("nan")), []).append(path)
    rng = random.Random(args.seed)
    chosen: list[Path] = []
    per_group = max(args.sample // max(len(groups), 1), 1)
    for key in sorted(groups, key=str):
        bucket = sorted(groups[key])
        rng.shuffle(bucket)
        chosen.extend(bucket[:per_group])

    rows, failures = [], []
    for index, path in enumerate(sorted(chosen), 1):
        recon = path.name.replace(".nii.gz", "")
        try:
            parse_volume_name(path.name)
            row = inspect(path, table.get(recon))
        except Exception as error:  # a single failure must not abort the pass
            failures.append({"error_class": type(error).__name__, "error": str(error)})
            continue
        rows.append(row)
        if index % 10 == 0:
            print(f"[hu-qc] {index}/{len(chosen)}", flush=True)

    frame = pd.DataFrame(rows)
    summary = {
        "generated_by": "scripts/ct_hu_qc.py",
        "volumes_on_disk": len(files),
        "volumes_inspected": len(rows),
        "read_failures": len(failures),
        "air_tolerance_hu": TOLERANCE,
        "verdict_as_stored": frame["verdict_as_stored"].value_counts().to_dict(),
        "verdict_if_intercept_applied": (
            frame["verdict_if_intercept_applied"].value_counts().to_dict()
        ),
        "padding_equals_csv_intercept": int(
            frame["padding_equals_csv_intercept"].sum()
        ),
        "scl_slope_is_nan_everywhere": bool(frame["scl_slope_is_nan"].all()),
        "scl_inter_is_nan_everywhere": bool(frame["scl_inter_is_nan"].all()),
        "air_peak_as_stored": {
            "min": int(frame["air_peak"].min()),
            "median": float(frame["air_peak"].median()),
            "max": int(frame["air_peak"].max()),
        },
        "by_intercept_group": {
            str(key): {
                "n": int(len(group)),
                "air_peak_median_as_stored": float(group["air_peak"].median()),
                "stored_min": sorted(set(group["stored_min"].tolist())),
                "verdict_as_stored": group["verdict_as_stored"]
                .value_counts()
                .to_dict(),
            }
            for key, group in frame.groupby("csv_rescale_intercept")
        },
        "failures": failures,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    tmp.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.out)
    print(json.dumps({k: v for k, v in summary.items() if k != "failures"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
