#!/usr/bin/env python3
"""WP-3 CT-RATE audit, metadata and labels only -- no volume bytes are read.

Covers every WP-3 item that does not require opening a NIfTI: label sanity, join rates,
per-class positives at reconstruction / scan / patient level, co-occurrence, the
patient-scan-reconstruction hierarchy, report duplication and cross-split near-duplicates,
the non-chest exclusion lists, spacing/shape distributions taken from the metadata table,
the Lymphadenopathy-specific audit, and an inventory of the metadata fields that could
support a canonical-reconstruction rule.

Writes JSON + CSV into the output directory. No decisions are taken and no thresholds are
applied; this only produces the counts the decision memos will cite.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

VOLNAME = re.compile(r"^((?:train|valid)_\d+)_([a-z]+)_(\d+)\.nii\.gz$")


def parse_volume_names(names: pd.Series) -> pd.DataFrame:
    """Split VolumeName into patient / scan / reconstruction keys.

    CT-RATE names volumes ``<split>_<patient>_<scan letter>_<reconstruction>.nii.gz``, so
    the sample unit (scan) and the split unit (patient) are both derivable from the name.
    """
    m = names.str.extract(VOLNAME)
    m.columns = ["patient_id", "scan_letter", "reconstruction_index"]
    out = pd.DataFrame(
        {
            "volume_name": names.values,
            "patient_id": m["patient_id"].values,
            "scan_id": (m["patient_id"] + "_" + m["scan_letter"]).values,
            "reconstruction_index": pd.to_numeric(
                m["reconstruction_index"], errors="coerce"
            ).values,
        }
    )
    return out


def dist(series: pd.Series) -> dict[str, object]:
    """Compact distribution summary for an integer-valued series."""
    vc = series.value_counts().sort_index()
    return {
        "n": int(series.shape[0]),
        "min": int(series.min()),
        "max": int(series.max()),
        "mean": round(float(series.mean()), 4),
        "median": float(series.median()),
        "histogram": {str(k): int(v) for k, v in vc.items()},
    }


def audit_split(md_root: Path, split: str, out: Path) -> dict[str, object]:
    files = {
        "train": (
            "metadata/train_metadata.csv",
            "multi_abnormality_labels/train_predicted_labels.csv",
            "radiology_text_reports/train_reports.csv",
            "metadata/no_chest_train.txt",
        ),
        "valid": (
            "metadata/validation_metadata.csv",
            "multi_abnormality_labels/valid_predicted_labels.csv",
            "radiology_text_reports/validation_reports.csv",
            "metadata/no_chest_valid.txt",
        ),
    }[split]
    meta_f, lab_f, rep_f, nochest_f = (md_root / f for f in files)

    meta = pd.read_csv(meta_f)
    lab = pd.read_csv(lab_f)
    rep = pd.read_csv(rep_f)

    res: dict[str, object] = {"split": split}
    res["files"] = {
        "metadata": str(meta_f.name),
        "labels": str(lab_f.name),
        "reports": str(rep_f.name),
        "no_chest": str(nochest_f.name),
    }

    # ---- shapes and identifier columns -------------------------------------------------
    id_meta, id_lab = meta.columns[0], lab.columns[0]
    id_rep = rep.columns[0]
    res["row_counts"] = {"metadata": len(meta), "labels": len(lab), "reports": len(rep)}
    res["id_columns"] = {"metadata": id_meta, "labels": id_lab, "reports": id_rep}
    res["metadata_columns"] = list(meta.columns)
    res["report_columns"] = list(rep.columns)

    label_cols = [c for c in lab.columns if c != id_lab]
    res["label_columns"] = label_cols
    res["n_label_columns"] = len(label_cols)

    # ---- label sanity: strictly 0/1, no missing ----------------------------------------
    vals = sorted({v for c in label_cols for v in pd.unique(lab[c])})
    res["label_value_domain"] = [
        int(v) if float(v).is_integer() else float(v) for v in vals
    ]
    res["label_values_are_binary_0_1"] = set(vals) <= {0, 1}
    res["label_nan_count"] = int(lab[label_cols].isna().sum().sum())

    # ---- join rates --------------------------------------------------------------------
    mset, lset, rset = set(meta[id_meta]), set(lab[id_lab]), set(rep[id_rep])
    res["join_rates"] = {
        "metadata_ids": len(mset),
        "label_ids": len(lset),
        "report_ids": len(rset),
        "labels_matched_in_metadata": len(lset & mset),
        "labels_unmatched_in_metadata": len(lset - mset),
        "metadata_unmatched_in_labels": len(mset - lset),
        "label_to_metadata_join_pct": round(
            100 * len(lset & mset) / max(len(lset), 1), 4
        ),
        "reports_matched_in_metadata": len(rset & mset),
        "reports_unmatched_in_metadata": len(rset - mset),
        "report_to_metadata_join_pct": round(
            100 * len(rset & mset) / max(len(rset), 1), 4
        ),
        "duplicate_metadata_ids": int(len(meta) - len(mset)),
        "duplicate_label_ids": int(len(lab) - len(lset)),
        "duplicate_report_ids": int(len(rep) - len(rset)),
    }

    # ---- hierarchy: patient / scan / reconstruction ------------------------------------
    keys = parse_volume_names(meta[id_meta].astype(str))
    res["name_parse_failures"] = int(keys["patient_id"].isna().sum())
    res["hierarchy"] = {
        "reconstructions": int(len(keys)),
        "scans": int(keys["scan_id"].nunique()),
        "patients": int(keys["patient_id"].nunique()),
        "reconstructions_per_patient": round(
            len(keys) / max(keys["patient_id"].nunique(), 1), 4
        ),
        "scans_per_patient": round(
            keys["scan_id"].nunique() / max(keys["patient_id"].nunique(), 1), 4
        ),
    }
    res["reconstructions_per_scan"] = dist(keys.groupby("scan_id").size())
    res["scans_per_patient_dist"] = dist(
        keys.groupby("patient_id")["scan_id"].nunique()
    )
    # A scan with >1 reconstruction is the population DM-003 has to rule on.
    per_scan = keys.groupby("scan_id").size()
    res["multi_reconstruction_scans"] = {
        "scans_with_more_than_one": int((per_scan > 1).sum()),
        "pct_of_scans": round(100 * float((per_scan > 1).mean()), 4),
        "reconstructions_in_those_scans": int(per_scan[per_scan > 1].sum()),
    }

    # ---- positives at three units ------------------------------------------------------
    lab2 = lab.merge(keys, left_on=id_lab, right_on="volume_name", how="left")
    rows = []
    for c in label_cols:
        rec_pos = int(lab2[c].sum())
        scan_pos = int(lab2.groupby("scan_id")[c].max().sum())
        pat_pos = int(lab2.groupby("patient_id")[c].max().sum())
        n_pat = int(lab2["patient_id"].nunique())
        rows.append(
            {
                "class": c,
                "recon_positive": rec_pos,
                "recon_negative": len(lab2) - rec_pos,
                "scan_positive": scan_pos,
                "patient_positive": pat_pos,
                "patient_negative": n_pat - pat_pos,
                "patient_prevalence_pct": round(100 * pat_pos / max(n_pat, 1), 4),
            }
        )
    counts = pd.DataFrame(rows).sort_values("patient_positive", ascending=False)
    counts.to_csv(out / f"ctrate_{split}_class_counts.csv", index=False)
    res["class_counts_csv"] = f"ctrate_{split}_class_counts.csv"
    res["labels_per_reconstruction"] = dist(lab[label_cols].sum(axis=1).astype(int))
    res["all_negative_reconstructions"] = int((lab[label_cols].sum(axis=1) == 0).sum())

    # ---- co-occurrence (patient level, the unit splits are made on) --------------------
    pat_lab = lab2.groupby("patient_id")[label_cols].max()
    co = pat_lab.T.dot(pat_lab)
    co.to_csv(out / f"ctrate_{split}_cooccurrence_patient.csv")
    res["cooccurrence_csv"] = f"ctrate_{split}_cooccurrence_patient.csv"

    # ---- non-chest exclusion list ------------------------------------------------------
    nochest = [ln.strip() for ln in open(nochest_f) if ln.strip()]
    nc_keys = parse_volume_names(pd.Series([Path(x).name for x in nochest]))
    res["no_chest"] = {
        "listed_entries": len(nochest),
        "distinct_reconstructions": int(nc_keys["volume_name"].nunique()),
        "distinct_scans": int(nc_keys["scan_id"].nunique()),
        "distinct_patients": int(nc_keys["patient_id"].nunique()),
        "present_in_metadata": int(len({Path(x).name for x in nochest} & mset)),
    }

    # ---- spacing / shape from metadata (no volume read) --------------------------------
    numeric_like = [
        c
        for c in meta.columns
        if any(
            k in c.lower()
            for k in (
                "spacing",
                "thickness",
                "rows",
                "columns",
                "slice",
                "rescale",
                "kvp",
                "exposure",
                "current",
                "pitch",
                "reconstruction",
                "kernel",
                "manufacturer",
            )
        )
    ]
    res["candidate_canonical_fields"] = {}
    for c in numeric_like:
        col = meta[c]
        entry: dict[str, object] = {
            "dtype": str(col.dtype),
            "n_missing": int(col.isna().sum()),
            "n_unique": int(col.nunique(dropna=True)),
        }
        num = pd.to_numeric(col, errors="coerce")
        if num.notna().sum() > 0.5 * len(col):
            entry["numeric_summary"] = {
                "min": float(np.nanmin(num)),
                "p50": float(np.nanpercentile(num.dropna(), 50)),
                "max": float(np.nanmax(num)),
                "n_nan": int(num.isna().sum()),
            }
        if col.nunique(dropna=True) <= 25:
            entry["value_counts"] = {
                str(k): int(v)
                for k, v in col.value_counts(dropna=False).head(25).items()
            }
        res["candidate_canonical_fields"][c] = entry

    # ---- reports: duplication ----------------------------------------------------------
    # pandas 3 gives string columns a StringDtype, not object, so select by inferred
    # kind rather than by dtype identity.
    text_cols = [
        c
        for c in rep.columns
        if c != id_rep
        and pd.api.types.infer_dtype(rep[c], skipna=True)
        in ("string", "unicode", "mixed")
    ]
    joined = (
        rep[text_cols].fillna("").agg(" ".join, axis=1)
        if text_cols
        else pd.Series([""] * len(rep))
    )
    norm = joined.str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
    digests = norm.map(lambda s: hashlib.sha1(s.encode()).hexdigest())
    dup = digests.value_counts()
    res["reports_duplication"] = {
        "text_columns_used": text_cols,
        "reports": len(rep),
        "distinct_normalised_texts": int(digests.nunique()),
        "exact_duplicate_groups": int((dup > 1).sum()),
        "reports_in_duplicate_groups": int(dup[dup > 1].sum()),
        "empty_normalised_texts": int((norm == "").sum()),
    }
    pd.DataFrame({"text_sha1": digests, "volume_name": rep[id_rep]}).to_csv(
        out / f"ctrate_{split}_report_text_digests.csv", index=False
    )

    return res


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--metadata-root", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    md_root, out = Path(args.metadata_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {"audit": "WP-3 CT-RATE metadata-only", "splits": {}}
    for split in ("valid", "train"):
        print(f"auditing {split} ...", flush=True)
        report["splits"][split] = audit_split(md_root, split, out)

    # ---- cross-split checks ------------------------------------------------------------
    tr = pd.read_csv(md_root / "metadata/train_metadata.csv")
    va = pd.read_csv(md_root / "metadata/validation_metadata.csv")
    tk = parse_volume_names(tr[tr.columns[0]].astype(str))
    vk = parse_volume_names(va[va.columns[0]].astype(str))
    report["cross_split"] = {
        "train_patients": int(tk["patient_id"].nunique()),
        "valid_patients": int(vk["patient_id"].nunique()),
        "patient_id_overlap": int(len(set(tk["patient_id"]) & set(vk["patient_id"]))),
        "note": "train_* and valid_* prefixes make the namespaces disjoint by construction; "
        "the overlap count verifies that rather than assuming it.",
    }
    # Cross-split near-duplicate reports, by normalised text digest.
    d_tr = pd.read_csv(out / "ctrate_train_report_text_digests.csv")
    d_va = pd.read_csv(out / "ctrate_valid_report_text_digests.csv")
    shared = set(d_tr["text_sha1"]) & set(d_va["text_sha1"])
    report["cross_split"]["report_text_digests_shared_train_valid"] = len(shared)
    report["cross_split"]["train_volumes_with_shared_report_text"] = int(
        d_tr["text_sha1"].isin(shared).sum()
    )
    report["cross_split"]["valid_volumes_with_shared_report_text"] = int(
        d_va["text_sha1"].isin(shared).sum()
    )

    # ---- Lymphadenopathy-specific -----------------------------------------------------
    lym: dict[str, object] = {}
    for split, lf in (
        ("train", "multi_abnormality_labels/train_predicted_labels.csv"),
        ("valid", "multi_abnormality_labels/valid_predicted_labels.csv"),
    ):
        lab = pd.read_csv(md_root / lf)
        idc = lab.columns[0]
        col = [c for c in lab.columns if c.lower() == "lymphadenopathy"]
        if not col:
            lym[split] = "MISSING label column"
            continue
        c = col[0]
        keys = parse_volume_names(lab[idc].astype(str))
        lab2 = pd.concat(
            [lab.reset_index(drop=True), keys.reset_index(drop=True)], axis=1
        )
        # Within-scan disagreement between reconstructions of the same scan is the
        # label-consistency signal that motivated the separate audit.
        g = lab2.groupby("scan_id")[c]
        multi = g.count() > 1
        disagree = (g.nunique() > 1) & multi
        lym[split] = {
            "recon_positive": int(lab2[c].sum()),
            "scan_positive": int(g.max().sum()),
            "patient_positive": int(lab2.groupby("patient_id")[c].max().sum()),
            "scans_with_multiple_reconstructions": int(multi.sum()),
            "scans_whose_reconstructions_disagree": int(disagree.sum()),
            "disagreement_pct_of_multi_recon_scans": round(
                100 * float(disagree.sum()) / max(int(multi.sum()), 1), 4
            ),
        }
        # Same statistic for every class, so Lymphadenopathy can be compared, not just described.
        allcls = {}
        for cc in [x for x in lab.columns if x != idc]:
            gg = lab2.groupby("scan_id")[cc]
            dis = (gg.nunique() > 1) & multi
            allcls[cc] = round(100 * float(dis.sum()) / max(int(multi.sum()), 1), 4)
        lym[f"{split}_within_scan_disagreement_pct_all_classes"] = dict(
            sorted(allcls.items(), key=lambda kv: -kv[1])
        )
    report["lymphadenopathy"] = lym

    tmp = out / "ctrate_metadata_audit.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, default=str))
    tmp.replace(out / "ctrate_metadata_audit.json")
    print(f"wrote {out / 'ctrate_metadata_audit.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
