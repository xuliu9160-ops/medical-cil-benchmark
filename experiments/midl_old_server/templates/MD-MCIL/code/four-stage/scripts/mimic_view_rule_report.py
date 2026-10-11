"""Apply the ruled DM-006 view rule to MIMIC-CXR metadata and report its effect.

Metadata only -- no pixel is read, and no restricted identifier is written to
the report. The report carries counts, rates and distributions; per-study rows
stay out of it (brief §11).

Answers, in one pass:

1. the final ``ViewPosition`` -> class mapping table, every distinct value;
2. the image and study cost of the rule, overall and per official split;
3. why studies are dropped -- no recorded view at all, versus recorded views
   none of which are frontal;
4. the canonical-frontal selection distribution, including how often the
   ``dicom_id`` tie-break is what actually decides;
5. **whether the test split's higher drop rate has a systematic cause** -- the
   ruling asked for this specifically. Checked against acquisition year.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.views import (  # noqa: E402
    FRONTAL_AP,
    FRONTAL_PA,
    NON_FRONTAL,
    VIEW_UNKNOWN,
    classify_view,
)

FRONTAL = (FRONTAL_PA, FRONTAL_AP)


def load(root: Path) -> pd.DataFrame:
    meta = pd.read_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz")
    split = pd.read_csv(root / "mimic-cxr-2.0.0-split.csv.gz")
    frame = meta.merge(
        split[["dicom_id", "split"]], on="dicom_id", how="left", validate="1:1"
    )
    frame["view_class"] = frame["ViewPosition"].map(classify_view)
    frame["is_frontal"] = frame["view_class"].isin(FRONTAL)
    frame["view_known"] = frame["view_class"] != VIEW_UNKNOWN
    return frame


def mapping_table(frame: pd.DataFrame) -> list[dict]:
    """Every distinct ``ViewPosition`` value and what the rule does with it."""
    grouped = (
        frame.groupby(frame["ViewPosition"].fillna("<missing>"), dropna=False)
        .agg(images=("dicom_id", "size"), view_class=("view_class", "first"))
        .reset_index()
        .rename(columns={"ViewPosition": "view_position"})
    )
    grouped = grouped.sort_values(["view_class", "images"], ascending=[True, False])
    return [
        {
            "view_position": str(row.view_position),
            "images": int(row.images),
            "resolves_to": str(row.view_class),
            "kept": bool(row.view_class in FRONTAL),
        }
        for row in grouped.itertuples()
    ]


def study_costs(frame: pd.DataFrame) -> dict:
    """Study- and image-level cost of the rule, overall and per split."""
    per_study = frame.groupby("study_id").agg(
        has_frontal=("is_frontal", "any"),
        any_view_known=("view_known", "any"),
        images=("dicom_id", "size"),
    )
    # A study's split is well defined: the release assigns splits per study.
    study_split = frame.groupby("study_id")["split"].agg(
        lambda values: values.dropna().iloc[0] if values.notna().any() else "<none>"
    )
    per_study["split"] = study_split
    kept = per_study["has_frontal"]

    out = {
        "studies_total": int(len(per_study)),
        "studies_kept": int(kept.sum()),
        "studies_dropped": int((~kept).sum()),
        "studies_dropped_rate": round(float((~kept).mean()), 6),
        "images_total": int(len(frame)),
        "images_in_dropped_studies": int(per_study.loc[~kept, "images"].sum()),
        "images_frontal": int(frame["is_frontal"].sum()),
        "images_non_frontal": int((frame["view_class"] == NON_FRONTAL).sum()),
        "images_view_unknown": int((frame["view_class"] == VIEW_UNKNOWN).sum()),
        # Of the dropped studies: those with no recorded view anywhere are a
        # metadata gap; those with views, none frontal, are genuine laterals.
        "dropped_no_recorded_view": int((~kept & ~per_study["any_view_known"]).sum()),
        "dropped_has_views_none_frontal": int(
            (~kept & per_study["any_view_known"]).sum()
        ),
        "per_split": {},
    }
    for name, group in per_study.groupby("split"):
        drop = ~group["has_frontal"]
        out["per_split"][str(name)] = {
            "studies_total": int(len(group)),
            "studies_dropped": int(drop.sum()),
            "studies_dropped_rate": round(float(drop.mean()), 6),
            "images_total": int(group["images"].sum()),
            "images_in_dropped_studies": int(group.loc[drop, "images"].sum()),
            "dropped_no_recorded_view": int((drop & ~group["any_view_known"]).sum()),
            "dropped_has_views_none_frontal": int(
                (drop & group["any_view_known"]).sum()
            ),
        }
    return out


def canonical_selection(frame: pd.DataFrame) -> dict:
    """What the canonical-frontal sub-rule ends up choosing, and by what.

    ``decided_by`` distinguishes the three ways a study can be resolved: only
    one frontal image exists; the PA-over-AP preference separates them; or both
    are the same class and the ``dicom_id`` order is what picks the winner.
    """
    frontal = frame.loc[frame["is_frontal"], ["study_id", "dicom_id", "view_class"]]
    frontal = frontal.sort_values(["study_id", "view_class", "dicom_id"])
    counts = frontal.groupby("study_id")["view_class"].agg(
        n="size", n_pa=lambda values: int((values == FRONTAL_PA).sum())
    )
    chosen = frontal.groupby("study_id").first()

    single = counts["n"] == 1
    # PA present and AP present -> the preference is what decides.
    by_preference = (~single) & (counts["n_pa"] > 0) & (counts["n_pa"] < counts["n"])
    by_tiebreak = (~single) & ~by_preference
    return {
        "studies_with_frontal": int(len(counts)),
        "frontal_per_study": {
            str(k): int(v) for k, v in counts["n"].value_counts().sort_index().items()
        },
        "chosen_class": {
            str(k): int(v) for k, v in chosen["view_class"].value_counts().items()
        },
        "decided_by": {
            "only_one_frontal": int(single.sum()),
            "pa_over_ap_preference": int(by_preference.sum()),
            "dicom_id_tiebreak": int(by_tiebreak.sum()),
        },
    }


def test_excess_investigation(frame: pd.DataFrame) -> dict:
    """Is the test split's higher drop rate systematic?

    The ruling asked whether the relative excess concentrates somewhere, e.g. in
    a year range. Acquisition year comes from ``StudyDate`` (``YYYYMMDD``), which
    MIMIC date-shifts per patient; the shift preserves ordering within a patient
    but not the true calendar year, so this is a *relative* comparison between
    splits over the same shifted axis, which is exactly what is needed here.
    """
    per_study = frame.groupby("study_id").agg(
        has_frontal=("is_frontal", "any"),
        any_view_known=("view_known", "any"),
        year=("StudyDate", lambda values: int(str(int(values.iloc[0]))[:4])),
    )
    per_study["split"] = frame.groupby("study_id")["split"].agg(
        lambda values: values.dropna().iloc[0] if values.notna().any() else "<none>"
    )
    per_study["images"] = frame.groupby("study_id")["dicom_id"].size()

    by_year = {}
    for (split, year), group in per_study.groupby(["split", "year"]):
        by_year.setdefault(str(split), {})[int(year)] = {
            "studies": int(len(group)),
            "dropped": int((~group["has_frontal"]).sum()),
            "dropped_rate": round(float((~group["has_frontal"]).mean()), 6),
        }

    # The competing explanation: study size. A one-image study is far more
    # likely to be dropped than a five-image study, so a split with smaller
    # studies drops more without any view-specific cause at all.
    by_size = {}
    for split, group in per_study.groupby("split"):
        sizes = group["images"].clip(upper=4)
        by_size[str(split)] = {
            "mean_images_per_study": round(float(group["images"].mean()), 4),
            "share_single_image_study": round(float((group["images"] == 1).mean()), 6),
            "dropped_rate_by_study_size": {
                str(int(size)): round(float((~sub["has_frontal"]).mean()), 6)
                for size, sub in group.groupby(sizes)
            },
        }
    return {"dropped_rate_by_year": by_year, "study_size": by_size}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    frame = load(args.root)
    report = {
        "generated_by": "scripts/mimic_view_rule_report.py",
        "rule": "DM-006 Option 1 (applied to every split, test included)",
        "source": "mimic-cxr-2.0.0-metadata.csv.gz + mimic-cxr-2.0.0-split.csv.gz",
        "mapping_table": mapping_table(frame),
        "cost": study_costs(frame),
        "canonical_selection": canonical_selection(frame),
        "test_excess": test_excess_investigation(frame),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".part")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
