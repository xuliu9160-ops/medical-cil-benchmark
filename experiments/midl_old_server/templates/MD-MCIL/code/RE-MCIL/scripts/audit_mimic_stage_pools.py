"""Metadata-only measurements for DM-006 (view selection) and DM-008 (stage pools).

Two questions, one pass over the MIMIC-CXR-JPG metadata, because both need the
same study/image/patient join and neither touches a pixel.

DM-006 -- if we keep only studies that contain at least one image whose
`ViewPosition` is an explicit frontal projection (PA or AP), how many images and
how many studies are lost, and how does that loss distribute over the official
splits?  Images whose view is not recorded are counted separately: they are
`view_unknown`, not "lateral", and we do not infer a projection from pixels.

DM-008 -- under `supervision_policy = "introduced_only"`, each stage supervises
only the classes introduced at that stage.  A 2D study with no observed label in
that stage's 2D supervision domain contributes a gradient of exactly zero.  This
measures, per stage, how large the 2D training pool is once such studies are
filtered out, and how many positives the stage's classes retain.

Emits JSON on stdout and to --out.  No identifiers are printed: every number here
is a count, a ratio or a distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# The 2D supervision domain per stage, read from the protocol rather than
# hard-coded, but the class order is fixed here for a stable report layout.
FRONTAL_VIEWS = ("PA", "AP")

# CheXpert four-state encoding.  Per brief section 3 law 1, uncertain (-1) and blank
# are both *unobserved*: they must be masked, never encoded as negative.  So an
# "observed" label is exactly a value in {0, 1}.
OBSERVED = (0.0, 1.0)


def load_protocol_2d_domains(protocol_path: Path) -> list[tuple[str, list[str]]]:
    spec = json.loads(protocol_path.read_text())
    out = []
    for stage in spec["stages"]:
        out.append(
            (stage["name"], list(stage["supervised_classes_by_source"]["native_2d"]))
        )
    return out


def observed_mask(frame: pd.DataFrame, columns: list[str]) -> pd.Series:
    """True where at least one of `columns` holds an observed (0 or 1) value."""
    any_observed = pd.Series(False, index=frame.index)
    for col in columns:
        any_observed |= frame[col].isin(OBSERVED)
    return any_observed


def dm006_view_selection(meta: pd.DataFrame, split: pd.DataFrame) -> dict:
    """How much does the 'study must contain an explicit frontal' rule cost?"""
    view = meta["ViewPosition"]
    meta = meta.assign(
        is_frontal=view.isin(FRONTAL_VIEWS),
        view_known=view.notna() & (view.astype("string").str.strip() != ""),
    )
    joined = meta.merge(
        split[["dicom_id", "split"]], on="dicom_id", how="left", validate="one_to_one"
    )
    joined["split"] = joined["split"].fillna("__unassigned__")

    # A study is kept iff it has at least one explicitly frontal image.
    per_study = joined.groupby("study_id").agg(
        has_frontal=("is_frontal", "any"),
        n_images=("dicom_id", "size"),
        n_frontal=("is_frontal", "sum"),
        n_view_unknown=("view_known", lambda s: int((~s).sum())),
    )
    kept_studies = per_study.index[per_study["has_frontal"]]
    keep_study = joined["study_id"].isin(set(kept_studies))

    def counts(frame: pd.DataFrame) -> dict:
        return {
            "images": int(len(frame)),
            "studies": int(frame["study_id"].nunique()),
            "patients": int(frame["subject_id"].nunique()),
        }

    report: dict = {
        "rule": (
            "keep a study iff at least one of its images has ViewPosition in "
            f"{list(FRONTAL_VIEWS)}; view is taken from metadata only, never "
            "inferred from pixels"
        ),
        "total": counts(joined),
        "view_position_value_counts": {
            str(k): int(v)
            for k, v in view.value_counts(dropna=False)
            .sort_values(ascending=False)
            .items()
        },
        "images_by_view_class": {
            "explicit_frontal_PA_or_AP": int(joined["is_frontal"].sum()),
            "explicit_non_frontal": int(
                (joined["view_known"] & ~joined["is_frontal"]).sum()
            ),
            "view_unknown": int((~joined["view_known"]).sum()),
        },
        "studies_dropped_entirely": counts(joined[~keep_study]),
        "studies_kept": counts(joined[keep_study]),
        "images_dropped_within_kept_studies": {
            "non_frontal_but_view_known": int(
                (keep_study & joined["view_known"] & ~joined["is_frontal"]).sum()
            ),
            "view_unknown": int((keep_study & ~joined["view_known"]).sum()),
        },
        "frontal_images_per_kept_study": {
            str(k): int(v)
            for k, v in per_study.loc[kept_studies, "n_frontal"]
            .value_counts()
            .sort_index()
            .items()
        },
        "by_split": {},
    }

    for split_name, group in joined.groupby("split", sort=True):
        gkeep = group["study_id"].isin(set(kept_studies))
        report["by_split"][str(split_name)] = {
            "total": counts(group),
            "dropped": counts(group[~gkeep]),
            "kept": counts(group[gkeep]),
            "dropped_study_pct": round(
                100.0
                * group[~gkeep]["study_id"].nunique()
                / max(group["study_id"].nunique(), 1),
                4,
            ),
            "dropped_image_pct": round(
                100.0 * int((~gkeep).sum()) / max(len(group), 1), 4
            ),
            "view_unknown_images": int((~group["view_known"]).sum()),
        }

    # Why a study can be dropped: no image at all has a known view, versus every
    # known view is non-frontal.  These are different problems.
    dropped = per_study[~per_study["has_frontal"]]
    all_unknown = dropped["n_view_unknown"] == dropped["n_images"]
    report["dropped_study_reason"] = {
        "no_image_has_a_known_view": int(all_unknown.sum()),
        "has_known_views_but_none_frontal": int((~all_unknown).sum()),
    }
    return report


def dm008_stage_pools(
    labels: pd.DataFrame,
    meta: pd.DataFrame,
    split: pd.DataFrame,
    domains: list[tuple[str, list[str]]],
) -> dict:
    """Per-stage 2D training-pool size after the no-valid-label filter."""
    study_split = (
        split.groupby("study_id")["split"]
        .agg(lambda s: s.mode().iat[0])
        .rename("split")
    )
    frame = labels.merge(study_split, on="study_id", how="left")
    frame["split"] = frame["split"].fillna("__unassigned__")

    # Restrict to studies that actually have at least one image on record, so the
    # pool size is a count of trainable studies rather than of label rows.
    studies_with_images = set(meta["study_id"].unique())
    frame["has_image"] = frame["study_id"].isin(studies_with_images)

    report: dict = {
        "rule": (
            "a study enters stage T's 2D training pool iff at least one class in "
            "T's native_2d supervision domain has an observed label (0 or 1); "
            "uncertain (-1) and blank both count as unobserved per brief section 3 law 1"
        ),
        "label_rows_total": int(len(frame)),
        "label_rows_with_at_least_one_image": int(frame["has_image"].sum()),
        "stages": {},
    }

    for stage_name, classes in domains:
        keep = observed_mask(frame, classes) & frame["has_image"]
        pool = frame[keep]
        per_class = {}
        for col in classes:
            vals = pool[col]
            per_class[col] = {
                "positive_1": int((vals == 1.0).sum()),
                "negative_0": int((vals == 0.0).sum()),
                "uncertain_-1": int((vals == -1.0).sum()),
                "blank_nan": int(vals.isna().sum()),
            }
        # Same, but restricted to the official training split, which is what the
        # stage pool is actually drawn from.
        train_pool = pool[pool["split"] == "train"]
        per_class_train = {}
        for col in classes:
            vals = train_pool[col]
            per_class_train[col] = {
                "positive_1": int((vals == 1.0).sum()),
                "negative_0": int((vals == 0.0).sum()),
                "uncertain_-1": int((vals == -1.0).sum()),
                "blank_nan": int(vals.isna().sum()),
            }
        eligible = int(frame["has_image"].sum())
        report["stages"][stage_name] = {
            "supervised_classes_native_2d": classes,
            "pool_studies_all_splits": int(len(pool)),
            "excluded_studies_all_splits": eligible - int(len(pool)),
            "pool_pct_of_studies_with_images": round(
                100.0 * len(pool) / max(eligible, 1), 4
            ),
            "pool_studies_by_split": {
                str(k): int(v)
                for k, v in pool["split"].value_counts().sort_index().items()
            },
            "per_class_four_state_in_pool_all_splits": per_class,
            "official_train_split": {
                "pool_studies": int(len(train_pool)),
                "per_class_four_state": per_class_train,
            },
        }
    return report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--mimic-root",
        type=Path,
        default=Path("../../source_data/mimic_cxr_jpg_2.1.0"),
    )
    ap.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/protocols/md_mcil_v0.1.json"),
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    root = args.mimic_root
    meta = pd.read_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz", low_memory=False)
    split = pd.read_csv(root / "mimic-cxr-2.0.0-split.csv.gz")
    labels = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz")

    domains = load_protocol_2d_domains(args.protocol)
    report = {
        "source": {
            "metadata_rows": int(len(meta)),
            "split_rows": int(len(split)),
            "chexpert_label_rows": int(len(labels)),
        },
        "dm006_view_selection": dm006_view_selection(meta, split),
        "dm008_stage_pools": dm008_stage_pools(labels, meta, split, domains),
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(args.out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    tmp.replace(args.out)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
