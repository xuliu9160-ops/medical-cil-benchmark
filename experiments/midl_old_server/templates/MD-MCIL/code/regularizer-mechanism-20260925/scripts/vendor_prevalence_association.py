"""Half one of the acquisition-side exposure measurement: vendor -> prevalence.

Brief §3's acquisition-side corollary says an *inherited* property must be
disclosed **with a bound on the exposure**. Freeze report §21 names five
instances of the same chain; DM-003 §11 is the one whose exposure was recorded
as ``UNMEASURED``, and brief §3 law 12 does not allow a measurable question to
stay closed behind a derived number. Ruled 2026-09-07: split the residual
vendor-texture question into two halves that are each measurable, and report the
composition.

* **Half one (this script).** ``vendor -> prevalence``. Pure metadata, needs no
  volume, so it runs before the download completes. If the class labels barely
  vary by manufacturer then the whole channel is narrow whatever the pixels look
  like, and half two is not worth the effort.
* **Half two** (``ctrate_texture_stats.py``, computed during the WP-7 bulk
  conversion). ``texture -> vendor``: can a small fixed set of texture
  statistics, measured inside the body mask of the converted tensor, recover the
  manufacturer? That set is pinned **before** conversion starts, precisely so it
  cannot be chosen after seeing which statistic separates best.

The exposure is the composition of the two. Neither half alone is the answer:
a property the pixels cannot express leaks nothing, and a property that predicts
no label leaks nothing either.

**This measurement exists to disclose, not to intervene.** There is no remedy
available after the fact -- kernel harmonization would introduce a tuned
transform of its own (§3 law 13), and rebalancing cohorts by vendor is not
available on a frozen split. The value is that ``UNMEASURED`` becomes a number.

Design fixed before running (§3 law 13 -- no threshold or statistic chosen from
its own outcome):

* **Population** -- the 25,692 *canonical* 3D rows of the frozen benchmark, one
  per scan, taken from the seven ``ctrate_*`` manifests. Non-canonical
  reconstructions are excluded because they are not what any run reads. The
  exposure being bounded is the benchmark's, not the raw corpus's.
* **Vendor encodings, both reported** -- ``vendor_family`` merges the two
  Siemens spellings, ``vendor_string`` keeps all four raw strings. The split of
  one manufacturer into two strings is itself a storage convention, so the raw
  encoding can carry *more* site information than the family; reporting only the
  tidied one would hide that.
* **Effect sizes, not p-values** -- Cramer's V, the per-vendor prevalence range
  in percentage points, and the c-statistic of the vendor-prevalence rule (the
  ceiling on how well vendor *alone* can rank a class). p-values are reported
  beside them and never alone: at n = 25,692 significance is not evidence of
  size.
* **Second axis** -- vendor against cohort membership. The chain needs both
  links: a property that predicts the label but is spread evenly across cohorts
  moves no reported metric.

Restricted output (§11): counts, prevalences and statistics only. No scan
identifier, no patient identifier, no row of the manifest.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from remcil.protocol import load_protocol_spec  # noqa: E402

CTRATE_COHORTS = (
    "ctrate_t0_train",
    "ctrate_t0_dev",
    "ctrate_t1_train",
    "ctrate_t1_dev",
    "ctrate_t2_train",
    "ctrate_t2_dev",
    "ctrate_test",
)

#: The two Siemens spellings in CT-RATE's metadata are one manufacturer.
VENDOR_FAMILY = {
    "Philips": "Philips",
    "Siemens Healthineers": "Siemens",
    "SIEMENS": "Siemens",
    "PNMS": "PNMS",
}


def cramers_v(table: np.ndarray) -> tuple[float, float, int]:
    """Cramer's V for an r x c contingency table, with chi2 and dof beside it.

    No continuity or bias correction: the tables here have thousands of counts
    per cell, where the corrections change the third decimal and the reader has
    to wonder which convention was used.
    """
    total = table.sum()
    if total == 0:
        return float("nan"), float("nan"), 0
    row = table.sum(axis=1, keepdims=True)
    col = table.sum(axis=0, keepdims=True)
    expected = row @ col / total
    with np.errstate(divide="ignore", invalid="ignore"):
        terms = np.where(expected > 0, (table - expected) ** 2 / expected, 0.0)
    chi2 = float(terms.sum())
    dof = (table.shape[0] - 1) * (table.shape[1] - 1)
    k = min(table.shape) - 1
    v = float(np.sqrt(chi2 / (total * k))) if k > 0 else float("nan")
    return v, chi2, dof


def chi2_sf(chi2: float, dof: int) -> float:
    """Upper tail of the chi2 distribution, via the regularised gamma function."""
    if dof <= 0 or not np.isfinite(chi2):
        return float("nan")
    from math import erfc, exp, lgamma, sqrt

    # Series / continued fraction for Q(a, x); a = dof/2, x = chi2/2.
    a, x = dof / 2.0, chi2 / 2.0
    if x <= 0:
        return 1.0
    if dof == 1:
        return erfc(sqrt(x))
    if x < a + 1.0:
        term = 1.0 / a
        total = term
        n = a
        for _ in range(1000):
            n += 1.0
            term *= x / n
            total += term
            if abs(term) < abs(total) * 1e-15:
                break
        return 1.0 - total * exp(-x + a * np.log(x) - lgamma(a))
    tiny = 1e-300
    b = x + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < 1e-15:
            break
    return float(h * exp(-x + a * np.log(x) - lgamma(a)))


def group_auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """c-statistic with ties credited 0.5, computed exactly on grouped scores.

    The score here takes only as many distinct values as there are vendors, so
    the rank formula is written out over groups rather than over rows: it is the
    same number, and it makes plain that the ceiling on a categorical predictor
    is set by how the positives split across a handful of buckets.
    """
    pos = labels == 1
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores, kind="mergesort")
    s, y = scores[order], pos[order]
    concordant = 0.0
    seen_neg = 0
    i = 0
    while i < len(s):
        j = i
        while j < len(s) and s[j] == s[i]:
            j += 1
        tie_pos = int(y[i:j].sum())
        tie_neg = (j - i) - tie_pos
        concordant += tie_pos * seen_neg + 0.5 * tie_pos * tie_neg
        seen_neg += tie_neg
        i = j
    return float(concordant / (n_pos * n_neg))


def load_canonical(manifest_dir: Path) -> pd.DataFrame:
    """The distinct canonical 3D scans of the benchmark, one row each.

    The three ``ctrate_t*_dev`` cohorts are the *same* 2,412 scans re-declared at
    every stage, so they collapse to one pool -- after asserting they really are
    the same set, because collapsing them on the strength of their equal size
    would be exactly the kind of description-instead-of-behaviour §3 law 15 is
    about. The three train pools are disjoint and stay apart.
    """
    frames = {}
    for name in CTRATE_COHORTS:
        df = pd.read_parquet(manifest_dir / f"{name}.parquet")
        canonical = df[df["reconstruction_id"] == df["selected_reconstruction"]].copy()
        frames[name] = canonical

    dev_names = [n for n in CTRATE_COHORTS if n.endswith("_dev")]
    dev_sets = [frozenset(frames[n]["reconstruction_id"]) for n in dev_names]
    if len(set(dev_sets)) != 1:
        raise SystemExit("the per-stage dev cohorts are not the same scan set")
    kept = []
    for name, canonical in frames.items():
        if name in dev_names[1:]:
            continue
        canonical = canonical.copy()
        canonical["pool"] = "ctrate_dev" if name == dev_names[0] else name
        kept.append(canonical)

    out = pd.concat(kept, ignore_index=True)
    duplicated = int(out["reconstruction_id"].duplicated().sum())
    if duplicated:
        raise SystemExit(
            f"canonical rows are not disjoint across pools: {duplicated} repeats"
        )
    return out


def load_vendor(metadata_dir: Path) -> pd.DataFrame:
    frames = []
    for name in ("train_metadata.csv", "validation_metadata.csv"):
        frames.append(
            pd.read_csv(
                metadata_dir / name,
                usecols=["VolumeName", "Manufacturer", "ManufacturerModelName"],
            )
        )
    meta = pd.concat(frames, ignore_index=True)
    meta["reconstruction_id"] = meta["VolumeName"].str.replace(
        ".nii.gz", "", regex=False
    )
    meta["vendor_string"] = meta["Manufacturer"].astype(str)
    meta["vendor_family"] = meta["vendor_string"].map(VENDOR_FAMILY)
    unmapped = meta.loc[meta["vendor_family"].isna(), "vendor_string"].unique()
    if len(unmapped):
        raise SystemExit(f"unmapped manufacturer strings: {sorted(unmapped)}")
    return meta[
        ["reconstruction_id", "vendor_string", "vendor_family", "ManufacturerModelName"]
    ]


def class_matrix(rows: pd.DataFrame) -> np.ndarray:
    vectors = rows["global_target_vector"].to_numpy()
    return np.array([[int(ch) for ch in v] for v in vectors], dtype=np.int8)


def association_report(
    labels: np.ndarray, vendor: pd.Series, class_names: list[str]
) -> list[dict]:
    codes, levels = pd.factorize(vendor, sort=True)
    out = []
    for k, name in enumerate(class_names):
        y = labels[:, k]
        table = np.zeros((len(levels), 2), dtype=np.int64)
        for level_index in range(len(levels)):
            mask = codes == level_index
            table[level_index, 1] = int(y[mask].sum())
            table[level_index, 0] = int(mask.sum() - table[level_index, 1])
        v, chi2, dof = cramers_v(table)
        n_by_vendor = table.sum(axis=1)
        prevalence = np.where(
            n_by_vendor > 0, table[:, 1] / np.maximum(n_by_vendor, 1), np.nan
        )
        pooled = float(y.mean())
        scores = prevalence[codes]
        out.append(
            {
                "class": name,
                "n": int(len(y)),
                "positives": int(y.sum()),
                "pooled_prevalence": round(pooled, 6),
                "prevalence_by_vendor": {
                    str(levels[i]): round(float(prevalence[i]), 6)
                    for i in range(len(levels))
                },
                "n_by_vendor": {
                    str(levels[i]): int(n_by_vendor[i]) for i in range(len(levels))
                },
                "prevalence_range_pp": round(
                    float(np.nanmax(prevalence) - np.nanmin(prevalence)) * 100, 4
                ),
                "risk_ratio_max_min": round(
                    float(np.nanmax(prevalence) / max(np.nanmin(prevalence), 1e-12)), 4
                ),
                "cramers_v": round(v, 6),
                "vendor_only_auc": round(group_auc(scores, y), 6),
                "chi2": round(chi2, 3),
                "dof": dof,
                "p_value": chi2_sf(chi2, dof),
            }
        )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest-dir",
        type=Path,
        default=Path("@LICENSED_ROOT@/CIL/data/benchmark_v0.1.0/manifests"),
    )
    parser.add_argument(
        "--metadata-dir",
        type=Path,
        default=REPO_ROOT.parents[1] / "source_data/ctrate_metadata/metadata",
    )
    parser.add_argument(
        "--protocol",
        type=Path,
        default=REPO_ROOT / "configs/protocols/md_mcil_v0.1.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = load_canonical(args.manifest_dir)
    vendor = load_vendor(args.metadata_dir)
    merged = rows.merge(
        vendor, on="reconstruction_id", how="left", validate="one_to_one"
    )
    missing = int(merged["vendor_family"].isna().sum())
    if missing:
        raise SystemExit(f"{missing} canonical rows have no manufacturer in metadata")

    labels = class_matrix(merged)
    class_names = list(load_protocol_spec(args.protocol).global_classes)
    if labels.shape[1] != len(class_names):
        raise SystemExit(f"target vector width {labels.shape[1]} != {len(class_names)}")

    report: dict = {
        "population": {
            "canonical_3d_scans": int(len(merged)),
            "patients": int(merged["patient_id"].nunique()),
            "pools": {k: int(v) for k, v in merged["pool"].value_counts().items()},
        },
        "vendor_mix": {
            "family": {
                k: int(v) for k, v in merged["vendor_family"].value_counts().items()
            },
            "string": {
                k: int(v) for k, v in merged["vendor_string"].value_counts().items()
            },
            "model_levels": int(merged["ManufacturerModelName"].nunique()),
        },
    }

    # Axis 1 -- vendor against the label.
    for encoding in ("vendor_family", "vendor_string"):
        report[f"label_association_{encoding}"] = association_report(
            labels, merged[encoding], class_names
        )

    # Axis 2 -- vendor against cohort membership, and against train/test.
    for encoding in ("vendor_family", "vendor_string"):
        codes, levels = pd.factorize(merged[encoding], sort=True)
        pools, pool_levels = pd.factorize(merged["pool"], sort=True)
        table = np.zeros((len(levels), len(pool_levels)), dtype=np.int64)
        for i in range(len(merged)):
            table[codes[i], pools[i]] += 1
        v, chi2, dof = cramers_v(table)
        share = table / table.sum(axis=0, keepdims=True)
        report[f"cohort_association_{encoding}"] = {
            "cramers_v": round(v, 6),
            "chi2": round(chi2, 3),
            "dof": dof,
            "p_value": chi2_sf(chi2, dof),
            "share_by_pool": {
                str(pool_levels[j]): {
                    str(levels[i]): round(float(share[i, j]), 6)
                    for i in range(len(levels))
                }
                for j in range(len(pool_levels))
            },
        }

    # Axis 3 -- how much of the train/test prevalence difference is attributable
    # to the vendor mix. Axis 1 says vendor predicts the label; axis 2 says the
    # mix barely moves between pools. This is the two of them multiplied out into
    # the unit the harm is actually reported in: percentage points of prevalence.
    train_mask = merged["pool"].str.endswith("_train")
    test_mask = merged["pool"] == "ctrate_test"
    levels = sorted(merged["vendor_family"].unique())
    share_train = np.array(
        [float((merged.loc[train_mask, "vendor_family"] == v).mean()) for v in levels]
    )
    share_test = np.array(
        [float((merged.loc[test_mask, "vendor_family"] == v).mean()) for v in levels]
    )
    attributable = []
    for k, name in enumerate(class_names):
        y = labels[:, k]
        prev_train = np.array(
            [
                float(
                    y[
                        train_mask.to_numpy()
                        & (merged["vendor_family"] == v).to_numpy()
                    ].mean()
                )
                for v in levels
            ]
        )
        observed = float(
            y[test_mask.to_numpy()].mean() - y[train_mask.to_numpy()].mean()
        )
        explained = float(((share_test - share_train) * prev_train).sum())
        attributable.append(
            {
                "class": name,
                "observed_test_minus_train_pp": round(observed * 100, 4),
                "vendor_mix_attributable_pp": round(explained * 100, 4),
            }
        )
    report["vendor_attributable_shift"] = {
        "vendor_share_train": {
            levels[i]: round(float(share_train[i]), 6) for i in range(len(levels))
        },
        "vendor_share_test": {
            levels[i]: round(float(share_test[i]), 6) for i in range(len(levels))
        },
        "per_class": attributable,
        "max_abs_attributable_pp": max(
            abs(a["vendor_mix_attributable_pp"]) for a in attributable
        ),
        "max_abs_observed_pp": max(
            abs(a["observed_test_minus_train_pp"]) for a in attributable
        ),
    }

    fam = report["label_association_vendor_family"]
    report["summary"] = {
        "max_cramers_v": max(c["cramers_v"] for c in fam),
        "max_cramers_v_class": max(fam, key=lambda c: c["cramers_v"])["class"],
        "median_cramers_v": float(np.median([c["cramers_v"] for c in fam])),
        "max_vendor_only_auc": max(c["vendor_only_auc"] for c in fam),
        "max_vendor_only_auc_class": max(fam, key=lambda c: c["vendor_only_auc"])[
            "class"
        ],
        "median_vendor_only_auc": float(np.median([c["vendor_only_auc"] for c in fam])),
        "max_prevalence_range_pp": max(c["prevalence_range_pp"] for c in fam),
        "max_cramers_v_vendor_string": max(
            c["cramers_v"] for c in report["label_association_vendor_string"]
        ),
        "cohort_cramers_v_vendor_family": report["cohort_association_vendor_family"][
            "cramers_v"
        ],
        "max_abs_vendor_attributable_pp": report["vendor_attributable_shift"][
            "max_abs_attributable_pp"
        ],
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n")
    print(json.dumps(report["population"], indent=2))
    print(json.dumps(report["vendor_mix"], indent=2))
    print(
        json.dumps(report["vendor_attributable_shift"]["vendor_share_test"], indent=2)
    )
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
