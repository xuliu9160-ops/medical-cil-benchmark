#!/usr/bin/env python3
"""WP-2 MIMIC-CXR-JPG audit, metadata only (no image decoding).

Covers the WP-2 items that do not require opening a JPG: identifier join rates across
metadata / split / CheXpert-label / record-list tables, patient disjointness of the
official splits, images-per-study and studies-per-patient distributions, ViewPosition
counts, duplicate and orphan identifiers, the four-state (positive / negative /
uncertain / blank) count for every label, the shared-label prevalence and co-occurrence,
and the expert-labelled test subset.

Label semantics enforced here, per MASTER_BRIEF section 7 / WP-2:
  1 = positive, 0 = negative, -1 = uncertain -> mask, NaN/blank = unknown -> mask.
`No Finding` is reported but is NOT part of the global disease space.

Nothing is decided; view-selection remains a decision memo.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

# The five labels shared with CT-RATE, as CheXpert-labeler column names.
SHARED_5 = [
    "Lung Opacity",
    "Cardiomegaly",
    "Atelectasis",
    "Pleural Effusion",
    "Consolidation",
]


def dist(series: pd.Series) -> dict[str, object]:
    vc = series.value_counts().sort_index()
    head = {str(k): int(v) for k, v in list(vc.items())[:30]}
    return {
        "n": int(series.shape[0]),
        "min": int(series.min()),
        "max": int(series.max()),
        "mean": round(float(series.mean()), 4),
        "median": float(series.median()),
        "histogram_first_30": head,
        "histogram_truncated": len(vc) > 30,
    }


def four_state(col: pd.Series) -> dict[str, int]:
    """Count the four label states the protocol distinguishes."""
    return {
        "positive_1": int((col == 1).sum()),
        "negative_0": int((col == 0).sum()),
        "uncertain_-1": int((col == -1).sum()),
        "blank_nan": int(col.isna().sum()),
        "other_unexpected": int(
            col.notna().sum() - ((col == 1) | (col == 0) | (col == -1)).sum()
        ),
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--jpg-root", required=True, help="mimic-cxr-jpg/2.1.0 directory")
    p.add_argument(
        "--reports-root",
        required=True,
        help="mimic-cxr/2.1.0 directory (record/study lists)",
    )
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    jpg, rep_root, out = Path(args.jpg_root), Path(args.reports_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    R: dict[str, object] = {"audit": "WP-2 MIMIC-CXR-JPG metadata-only"}

    print("reading tables ...", flush=True)
    meta = pd.read_csv(jpg / "mimic-cxr-2.0.0-metadata.csv.gz")
    split = pd.read_csv(jpg / "mimic-cxr-2.0.0-split.csv.gz")
    chex = pd.read_csv(jpg / "mimic-cxr-2.0.0-chexpert.csv.gz")
    negbio = pd.read_csv(jpg / "mimic-cxr-2.0.0-negbio.csv.gz")
    expert = pd.read_csv(jpg / "mimic-cxr-2.1.0-test-set-labeled.csv")
    records = pd.read_csv(rep_root / "cxr-record-list.csv.gz")
    studies = pd.read_csv(rep_root / "cxr-study-list.csv.gz")

    R["tables"] = {
        "metadata": {"rows": len(meta), "columns": list(meta.columns)},
        "split": {"rows": len(split), "columns": list(split.columns)},
        "chexpert": {"rows": len(chex), "columns": list(chex.columns)},
        "negbio": {"rows": len(negbio), "columns": list(negbio.columns)},
        "expert_test_labeled": {"rows": len(expert), "columns": list(expert.columns)},
        "record_list": {"rows": len(records), "columns": list(records.columns)},
        "study_list": {"rows": len(studies), "columns": list(studies.columns)},
    }

    # ---- identifier join rates ---------------------------------------------------------
    print("join rates ...", flush=True)
    md = set(zip(meta.subject_id, meta.study_id, meta.dicom_id, strict=True))
    sd = set(zip(split.subject_id, split.study_id, split.dicom_id, strict=True))
    R["join_rates_image_level"] = {
        "metadata_triples": len(md),
        "split_triples": len(sd),
        "duplicate_rows_metadata": int(len(meta) - len(md)),
        "duplicate_rows_split": int(len(split) - len(sd)),
        "in_metadata_not_in_split": len(md - sd),
        "in_split_not_in_metadata": len(sd - md),
        "metadata_to_split_join_pct": round(100 * len(md & sd) / max(len(md), 1), 4),
        "record_list_rows": len(records),
        "records_dicom_ids": int(records.dicom_id.nunique()),
        "metadata_dicom_not_in_record_list": len(
            set(meta.dicom_id) - set(records.dicom_id)
        ),
        "record_list_dicom_not_in_metadata": len(
            set(records.dicom_id) - set(meta.dicom_id)
        ),
    }
    ms = set(zip(meta.subject_id, meta.study_id, strict=True))
    cs = set(zip(chex.subject_id, chex.study_id, strict=True))
    ns = set(zip(negbio.subject_id, negbio.study_id, strict=True))
    ss = set(zip(studies.subject_id, studies.study_id, strict=True))
    R["join_rates_study_level"] = {
        "metadata_studies": len(ms),
        "study_list_studies": len(ss),
        "chexpert_studies": len(cs),
        "negbio_studies": len(ns),
        "duplicate_rows_chexpert": int(len(chex) - len(cs)),
        "studies_with_chexpert_labels": len(ms & cs),
        "studies_without_chexpert_labels": len(ms - cs),
        "chexpert_studies_not_in_metadata": len(cs - ms),
        "study_label_coverage_pct": round(100 * len(ms & cs) / max(len(ms), 1), 4),
        "chexpert_vs_negbio_same_study_set": cs == ns,
    }

    # ---- official split: patient disjointness -----------------------------------------
    print("split disjointness ...", flush=True)
    by = {k: set(v.subject_id) for k, v in split.groupby("split")}
    R["official_split"] = {
        "images_per_split": {k: int(v) for k, v in split.split.value_counts().items()},
        "patients_per_split": {k: len(v) for k, v in by.items()},
        "studies_per_split": {
            k: int(v.groupby(["subject_id", "study_id"]).ngroups)
            for k, v in split.groupby("split")
        },
        "pairwise_patient_overlap": {
            f"{a}|{b}": len(by[a] & by[b])
            for i, a in enumerate(sorted(by))
            for b in sorted(by)[i + 1 :]
        },
        "all_splits_patient_disjoint": all(
            len(by[a] & by[b]) == 0
            for i, a in enumerate(sorted(by))
            for b in sorted(by)[i + 1 :]
        ),
    }

    # ---- distributions ----------------------------------------------------------------
    print("distributions ...", flush=True)
    R["images_per_study"] = dist(meta.groupby(["subject_id", "study_id"]).size())
    R["studies_per_patient"] = dist(meta.groupby("subject_id")["study_id"].nunique())
    R["images_per_patient"] = dist(meta.groupby("subject_id").size())
    R["totals"] = {
        "images": int(len(meta)),
        "studies": int(meta.groupby(["subject_id", "study_id"]).ngroups),
        "patients": int(meta.subject_id.nunique()),
    }

    # ---- ViewPosition ------------------------------------------------------------------
    vp = (
        meta["ViewPosition"]
        if "ViewPosition" in meta.columns
        else pd.Series(dtype=object)
    )
    R["view_position"] = {
        "value_counts_including_missing": {
            str(k): int(v) for k, v in vp.value_counts(dropna=False).items()
        },
        "missing": int(vp.isna().sum()),
        "n_distinct": int(vp.nunique(dropna=True)),
    }
    frontal = {"AP", "PA"}
    meta["_is_frontal"] = vp.isin(frontal)
    per_study_frontal = meta.groupby(["subject_id", "study_id"])["_is_frontal"].sum()
    R["frontal_availability_per_study"] = {
        "studies": int(per_study_frontal.shape[0]),
        "studies_with_zero_frontal": int((per_study_frontal == 0).sum()),
        "studies_with_exactly_one_frontal": int((per_study_frontal == 1).sum()),
        "studies_with_multiple_frontal": int((per_study_frontal > 1).sum()),
        "frontal_count_histogram": {
            str(k): int(v)
            for k, v in per_study_frontal.value_counts().sort_index().items()
        },
        "note": "AP/PA counted as frontal. The selection rule itself is a decision memo, "
        "not settled here.",
    }
    if "PerformedProcedureStepDescription" in meta.columns:
        R["view_position"]["procedure_desc_top20"] = {
            str(k): int(v)
            for k, v in meta["PerformedProcedureStepDescription"]
            .value_counts(dropna=False)
            .head(20)
            .items()
        }

    # ---- four-state label counts -------------------------------------------------------
    print("label states ...", flush=True)
    label_cols = [c for c in chex.columns if c not in ("subject_id", "study_id")]
    R["chexpert_label_columns"] = label_cols
    R["no_finding_is_excluded_from_disease_space"] = "No Finding" in label_cols
    rows = []
    for c in label_cols:
        st = four_state(chex[c])
        st["label"] = c
        st["in_global_disease_space"] = c != "No Finding"
        st["is_shared_with_ctrate"] = c in SHARED_5
        n = len(chex)
        st["masked_unknown_total"] = st["uncertain_-1"] + st["blank_nan"]
        st["masked_pct"] = round(100 * st["masked_unknown_total"] / n, 4)
        st["positive_pct"] = round(100 * st["positive_1"] / n, 4)
        rows.append(st)
    lab_df = pd.DataFrame(rows)[
        [
            "label",
            "in_global_disease_space",
            "is_shared_with_ctrate",
            "positive_1",
            "negative_0",
            "uncertain_-1",
            "blank_nan",
            "other_unexpected",
            "masked_unknown_total",
            "masked_pct",
            "positive_pct",
        ]
    ].sort_values("positive_1", ascending=False)
    lab_df.to_csv(out / "mimic_label_four_state_counts.csv", index=False)
    R["label_four_state_csv"] = "mimic_label_four_state_counts.csv"
    R["any_unexpected_label_value"] = int(lab_df["other_unexpected"].sum())

    # same table restricted to the five shared labels, per official split
    sp_study = split.drop_duplicates(["subject_id", "study_id"])[
        ["subject_id", "study_id", "split"]
    ]
    chex_sp = chex.merge(sp_study, on=["subject_id", "study_id"], how="left")
    R["shared5_four_state_by_split"] = {}
    for sname, grp in chex_sp.groupby("split", dropna=False):
        R["shared5_four_state_by_split"][str(sname)] = {
            c: four_state(grp[c]) for c in SHARED_5 if c in grp.columns
        }
    R["chexpert_studies_without_split_assignment"] = int(chex_sp["split"].isna().sum())

    # ---- shared-label co-occurrence (study level, positives only) ----------------------
    present = [c for c in SHARED_5 if c in chex.columns]
    pos = (chex[present] == 1).astype(int)
    (pos.T.dot(pos)).to_csv(out / "mimic_shared5_cooccurrence_study.csv")
    R["shared5_cooccurrence_csv"] = "mimic_shared5_cooccurrence_study.csv"
    R["shared5_positive_labels_per_study"] = dist(pos.sum(axis=1))

    # ---- expert-labelled test subset ---------------------------------------------------
    ecols = [
        c for c in expert.columns if c not in ("subject_id", "study_id", "dicom_id")
    ]
    R["expert_test_subset"] = {
        "rows": len(expert),
        "label_columns": ecols,
        "id_columns_present": [
            c for c in ("subject_id", "study_id", "dicom_id") if c in expert.columns
        ],
        "distinct_studies": int(
            expert.groupby(
                [c for c in ("subject_id", "study_id") if c in expert.columns]
            ).ngroups
        )
        if "study_id" in expert.columns
        else None,
        "distinct_patients": int(expert.subject_id.nunique())
        if "subject_id" in expert.columns
        else None,
        "four_state": {c: four_state(expert[c]) for c in ecols},
    }
    if "subject_id" in expert.columns:
        test_pat = by.get("test", set())
        R["expert_test_subset"]["patients_also_in_official_test"] = len(
            set(expert.subject_id) & test_pat
        )
        R["expert_test_subset"]["patients_not_in_official_test"] = len(
            set(expert.subject_id) - test_pat
        )

    tmp = out / "mimic_metadata_audit.json.tmp"
    tmp.write_text(json.dumps(R, indent=2, default=str))
    tmp.replace(out / "mimic_metadata_audit.json")
    print(f"wrote {out / 'mimic_metadata_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
