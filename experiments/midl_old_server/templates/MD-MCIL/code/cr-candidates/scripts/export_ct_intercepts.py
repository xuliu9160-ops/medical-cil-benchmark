"""Export the per-reconstruction ``RescaleIntercept`` table required by DM-007.

The table is keyed by **reconstruction**, never by scan and never by
manufacturer prefix. Three measured facts force that (see DM-007):

* ``RescaleIntercept`` is -1024 for Philips/PNMS/``SIEMENS`` and **-8192** for
  ``Siemens Healthineers`` -- 14,641 reconstructions, 29.17%, sitting 7,168 HU
  away if the correction is skipped.
* ``SIEMENS`` and ``Siemens Healthineers`` are different strings with different
  intercepts, so ``startswith("SIEMENS")`` mis-assigns 2,276 reconstructions.
* 2 train scans hold reconstructions whose intercepts **disagree within the
  scan**, so a scan-level key cannot be correct for both.

Also asserts ``RescaleSlope == 1`` everywhere, because the loader applies only
the intercept and a slope other than 1 would make that silently wrong.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.reconstruction import parse_volume_name  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ctrate-metadata", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    frames = []
    for name in ("train_metadata.csv", "validation_metadata.csv"):
        frames.append(
            pd.read_csv(args.ctrate_metadata / "metadata" / name)[
                ["VolumeName", "Manufacturer", "RescaleIntercept", "RescaleSlope"]
            ]
        )
    meta = pd.concat(frames, ignore_index=True)

    bad_slope = meta.loc[meta["RescaleSlope"] != 1]
    if len(bad_slope):
        raise SystemExit(
            f"{len(bad_slope)} reconstructions have RescaleSlope != 1; the "
            "loader applies only the intercept and would be wrong for these"
        )
    if meta["RescaleIntercept"].isna().any():
        raise SystemExit("RescaleIntercept is missing on some reconstructions")

    table = {}
    scan_values: dict[str, set] = {}
    for name, intercept in zip(
        meta["VolumeName"], meta["RescaleIntercept"], strict=True
    ):
        _patient, scan, recon = parse_volume_name(name)
        table[recon] = float(intercept)
        scan_values.setdefault(scan, set()).add(float(intercept))

    divergent = sorted(scan for scan, values in scan_values.items() if len(values) > 1)
    by_manufacturer = (
        meta.groupby(["Manufacturer", "RescaleIntercept"])
        .size()
        .reset_index(name="reconstructions")
    )

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    tmp.write_text(json.dumps(table, indent=0, sort_keys=True) + "\n")
    os.replace(tmp, args.out)

    report = {
        "generated_by": "scripts/export_ct_intercepts.py",
        "reconstructions": len(table),
        "scans": len(scan_values),
        "rescale_slope_is_one_everywhere": True,
        "intercept_counts": {
            str(key): int(value) for key, value in Counter(table.values()).most_common()
        },
        "by_manufacturer": [
            {
                "manufacturer": str(row.Manufacturer),
                "intercept": float(row.RescaleIntercept),
                "reconstructions": int(row.reconstructions),
            }
            for row in by_manufacturer.itertuples()
        ],
        # Reported as a count, not as ids: a scan_id is a restricted identifier
        # (brief §11).  The per-reconstruction key handles these correctly by
        # construction; the count exists so the fact stays visible.
        "scans_with_divergent_intercepts": len(divergent),
        "table_path": str(args.out),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(args.report.suffix + ".part")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.report)
    print(
        json.dumps(
            {k: v for k, v in report.items() if k != "by_manufacturer"}, indent=1
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
