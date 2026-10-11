#!/usr/bin/env python3
"""Group the orientation-fail rows by acquisition metadata. A lookup, not a study.

Ruled 2026-09-08, alongside classifying ``orientation_verdict`` as advisory
(DM-010 appendix A.2). The residual that classification leaves open is that
**no blocking-grade check on axis direction exists anywhere** -- direction
rests on the source affine, and the 42 failing rows are the only evidence
the affine might be wrong for some volume. Whether those 42 cluster by
manufacturer, model, reconstruction kernel or patient position decides
whether the residual has a shape (and belongs to brief §4's acquisition-side
pre-check) or is noise in an anatomical prior.

The instruction was to look once and report, not to pursue: this script
prints group counts against the converted corpus and stops. It draws no
conclusion, fits nothing and changes no verdict. It is not in
``PIPELINE_SOURCES`` and moves no digest.

Per brief §8.3.3, each group line carries the count **expected** at the
corpus-wide rate beside the count observed, so a group with no failures is
read as under-powered rather than clean.

Usage:
    python3 scripts/wp7_orientation_vendor_lookup.py \
        --quarantine <audit_workspace>/wp7/orientation_quarantine_batch1.csv \
        --sidecar    <audit_workspace>/wp7/ctrate_processed_sidecar_batch1.csv
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]

#: the acquisition columns to group by, in the order they are reported
GROUP_COLUMNS = (
    "Manufacturer",
    "ManufacturerModelName",
    "ConvolutionKernel",
    "PatientPosition",
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quarantine", type=Path, required=True)
    parser.add_argument("--sidecar", type=Path, required=True)
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=REPO_ROOT.parents[1] / "source_data/ctrate_metadata/metadata",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    fails = pd.read_csv(args.quarantine)
    corpus = pd.read_csv(args.sidecar, usecols=["reconstruction_id"])

    meta = pd.concat(
        [
            pd.read_csv(
                args.metadata_dir / name,
                usecols=["VolumeName", *GROUP_COLUMNS],
            )
            for name in ("train_metadata.csv", "validation_metadata.csv")
        ],
        ignore_index=True,
    )
    meta["reconstruction_id"] = meta["VolumeName"].str.replace(
        ".nii.gz", "", regex=False
    )
    meta = meta.drop_duplicates("reconstruction_id").set_index("reconstruction_id")

    missing = sorted(set(corpus["reconstruction_id"]) - set(meta.index))
    if missing:
        raise SystemExit(f"{len(missing)} converted rows have no metadata row")

    corpus = corpus.join(meta, on="reconstruction_id")
    fails = fails.join(meta, on="reconstruction_id")

    n_corpus = len(corpus)
    n_fail = len(fails)
    rate = n_fail / n_corpus
    lines: list[str] = [
        f"orientation fails {n_fail} / converted {n_corpus} = {rate:.4%}",
        "",
    ]

    for column in GROUP_COLUMNS:
        denom = corpus[column].astype(str).value_counts()
        numer = fails[column].astype(str).value_counts()
        lines.append(f"### {column}  ({denom.size} levels in the corpus)")
        lines.append(
            f"{'level':<34}{'fails':>7}{'converted':>11}{'rate':>9}{'expected':>10}"
        )
        table = pd.DataFrame({"converted": denom}).fillna(0)
        table["fails"] = numer.reindex(table.index).fillna(0).astype(int)
        table["rate"] = table["fails"] / table["converted"]
        table["expected"] = table["converted"] * rate
        table = table.sort_values(["fails", "converted"], ascending=[False, False])
        for level, row in table.iterrows():
            label = str(level)
            if len(label) > 32:
                label = label[:31] + "…"
            lines.append(
                f"{label:<34}{int(row.fails):>7}{int(row.converted):>11}"
                f"{row.rate:>8.2%}{row.expected:>10.1f}"
            )
        lines.append("")

    # unanimity, which is the check's own noise, cut the same way
    if "orientation_unanimous" in fails.columns:
        unanimous = fails["orientation_unanimous"].astype(str).value_counts()
        lines.append("### orientation_unanimous among the fails")
        for level, count in unanimous.items():
            lines.append(f"{level:<34}{count:>7}")
        lines.append("")

    text = "\n".join(lines)
    print(text)
    if args.out is not None:
        if args.out.exists():
            raise SystemExit(f"refusing to overwrite {args.out}")
        args.out.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
