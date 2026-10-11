"""DM-003: the candidate canonical-reconstruction rule, and its selection
distribution over the multi-reconstruction scans.

CT-RATE ships every reconstruction the hospital produced.  The benchmark's sample
unit is the *scan* (brief section 3 law 2), so exactly one reconstruction per scan has to
be named canonical.  The dataset authors state the clinical reason the
reconstructions differ (CT-RATE / CT-CLIP, Hamamci et al., primary text):

    "Sharper kernels, for instance, improve resolution for lung abnormalities,
    whereas smoother kernels are favored for assessing mediastinal issues [31].
    For that reason, we incorporate every reconstructed volume from the hospital
    database into our dataset."

The rule below follows that rationale: it prefers the **soft-tissue / standard**
kernel, because 7 of the 18 global classes are mediastinal or cardiac
(Cardiomegaly, Pericardial effusion, Lymphadenopathy, Hiatal hernia, Arterial
wall calcification, Coronary artery wall calcification, Medical material) and
those are the findings a sharp lung kernel degrades most, while lung findings
remain assessable on a standard kernel.

Hard requirements the rule satisfies (user ruling, 2026-09-06):

  * **Fully deterministic.**  The sort key is a total order on metadata values.
  * **Label-independent.**  No label column is read.  The rule cannot see any
    abnormality annotation, so it cannot bias prevalence.
  * **Stable tie-break.**  The final key is the reconstruction's own name, which
    is lexicographic and immutable.  Filesystem order, mtime and directory
    listing order are never consulted.

Emits JSON on stdout and to --out.  No identifier is printed.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.reconstruction import (  # noqa: E402
    SIEMENS_SOFT_MAX,
    canonical_reconstruction_key,
    classify_kernel,
    normalise_kernel,
)
from remcil.data.reconstruction import (
    VOLUME_NAME as VOLNAME,
)


def sort_key(row) -> tuple:
    """The total order.  `volume_name` last guarantees a unique winner.

    Delegates to `remcil.data.reconstruction`, which is the single definition of
    the frozen rule; this script is its audit harness, not a second copy of it.
    """
    return canonical_reconstruction_key(row["ConvolutionKernel"], row["_volume_name"])


def parse_names(frame: pd.DataFrame, name_col: str) -> pd.DataFrame:
    parsed = []
    for value in frame[name_col]:
        match = VOLNAME.match(str(value))
        if match is None:
            parsed.append((None, None, None))
        else:
            parsed.append((match.group(1), match.group(2), int(match.group(3))))
    out = frame.copy()
    out["_volume_name"] = frame[name_col].astype(str)
    out[["_patient", "_scan", "_recon"]] = pd.DataFrame(parsed, index=frame.index)
    out["_scan_key"] = out["_patient"] + "_" + out["_scan"]
    return out


def analyse(frame: pd.DataFrame, split: str, no_chest: Optional[set]) -> dict:
    name_col = next(c for c in frame.columns if "olumeName" in c)
    df = parse_names(frame, name_col)
    unparsed = int(df["_scan_key"].isna().sum())

    excluded_non_chest = 0
    if no_chest:
        before = len(df)
        df = df[~df["_volume_name"].isin(no_chest)]
        excluded_non_chest = before - len(df)

    sizes = df.groupby("_scan_key").size()
    multi_keys = set(sizes[sizes > 1].index)

    keys = df.apply(sort_key, axis=1)
    df = df.assign(_key=keys)
    chosen_idx = df.sort_values("_key").groupby("_scan_key", sort=False).head(1).index
    chosen = df.loc[chosen_idx]

    multi = df[df["_scan_key"].isin(multi_keys)]
    chosen_multi = chosen[chosen["_scan_key"].isin(multi_keys)]

    def family_counts(f: pd.DataFrame) -> dict:
        c = Counter(classify_kernel(v)[2] for v in f["ConvolutionKernel"])
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    def kernel_counts(f: pd.DataFrame) -> dict:
        c = Counter(normalise_kernel(v) for v in f["ConvolutionKernel"])
        return dict(sorted(c.items(), key=lambda kv: -kv[1]))

    # Which reconstruction index won?  If this were correlated with the trailing
    # number in the filename we would effectively be picking by filename, which
    # would be a much weaker rule than picking by kernel.
    recon_index = Counter(int(v) for v in chosen_multi["_recon"])

    # How often did the final lexicographic tie-break actually decide it?  A
    # high number would mean the kernel rule is not discriminating.
    decided_by_name = 0
    decided_by_sharpness = 0
    for _key, group in multi.groupby("_scan_key", sort=False):
        ranks = [classify_kernel(v)[:2] for v in group["ConvolutionKernel"]]
        best = min(ranks)
        n_best = sum(1 for r in ranks if r == best)
        if n_best > 1:
            decided_by_name += 1
        elif len({r[0] for r in ranks}) == 1:
            decided_by_sharpness += 1

    uncertain_chosen = int(
        sum(1 for v in chosen_multi["ConvolutionKernel"] if classify_kernel(v)[3])
    )

    return {
        "split": split,
        "reconstructions_considered": int(len(df)),
        "volume_names_unparsed": unparsed,
        "reconstructions_excluded_as_non_chest": excluded_non_chest,
        "scans": int(len(sizes)),
        "multi_reconstruction_scans": len(multi_keys),
        "canonical_selected": int(len(chosen)),
        "selection_distribution_multi_recon_scans": {
            "by_kernel_family": family_counts(chosen_multi),
            "by_kernel_value": kernel_counts(chosen_multi),
            "by_reconstruction_index_in_filename": dict(sorted(recon_index.items())),
        },
        "available_vs_selected_family_share": {
            "available": family_counts(multi),
            "selected": family_counts(chosen_multi),
        },
        "tie_break_usage_multi_recon_scans": {
            "decided_by_kernel_rank": len(multi_keys)
            - decided_by_name
            - decided_by_sharpness,
            "decided_by_sharpness_within_rank": decided_by_sharpness,
            "decided_by_lexicographic_volume_name": decided_by_name,
        },
        "canonical_with_uncertain_kernel_classification": uncertain_chosen,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--metadata-root",
        type=Path,
        default=Path("../../source_data/ctrate_metadata"),
    )
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument(
        "--exclude-non-chest",
        action="store_true",
        help="drop reconstructions listed in no_chest_{train,valid}.txt first",
    )
    args = ap.parse_args()

    root = args.metadata_root
    report = {
        "rule": {
            "primary": "prefer the soft-tissue / standard kernel (rank 0)",
            "then": "prefer the lower sharpness number within that rank",
            "tie_break": "lexicographically smallest VolumeName",
            "label_independent": True,
            "filesystem_independent": True,
            "siemens_soft_max_sharpness": SIEMENS_SOFT_MAX,
        },
        "splits": {},
    }

    for csv_name, split in (
        ("train_metadata.csv", "train"),
        ("validation_metadata.csv", "valid"),
    ):
        frame = pd.read_csv(root / "metadata" / csv_name)
        no_chest = None
        if args.exclude_non_chest:
            listing = root / "metadata" / f"no_chest_{split}.txt"
            if listing.exists():
                # The no_chest listings hold full relative paths
                # (`train/train_10100/train_10100_a/..._1.nii.gz`) while
                # `VolumeName` holds only the basename, so compare basenames.
                no_chest = {
                    ln.strip().rsplit("/", 1)[-1]
                    for ln in listing.read_text().splitlines()
                    if ln.strip()
                }
        report["splits"][split] = analyse(frame, split, no_chest)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.out)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
