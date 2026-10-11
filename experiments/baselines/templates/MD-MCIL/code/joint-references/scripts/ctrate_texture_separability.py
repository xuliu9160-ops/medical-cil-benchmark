"""Read half two back: can texture recover the manufacturer, and what does that cost?

**Written 2026-09-07, before the bulk conversion produced a single texture row.**
Pre-registering the statistics without pre-registering how they will be read
would leave the choice of read-out open, and the read-out is where a null result
is most easily turned into a finding. Model class, cross-validation scheme,
metrics and the composition rule are all fixed here in advance.

Inputs
------
* the texture sidecar written by ``scripts/wp7_convert_ct.py``
  (``ctrate_texture_stats_<tag>.csv``), twelve statistics per scan;
* ``audit_workspace/wp7/vendor_prevalence_association.json``, half one;
* the CT-RATE metadata, for the manufacturer label;
* the frozen manifests, for pool membership and patient identity.

Three questions, in order
-------------------------
1. **Distribution.** Median and IQR of each statistic per manufacturer. Reported
   whatever the classifier says, because a table a reader can check beats a
   single accuracy they have to trust.
2. **Separability.** Multinomial logistic regression on the twelve standardised
   statistics, **patient-grouped** 5-fold cross-validation, scored as balanced
   accuracy and macro one-vs-rest AUC against the three-class chance baseline.
   Grouping by patient is not a detail: two reconstructions of one patient share
   a scanner, and an ungrouped split would report the model recognising the
   patient as the model recognising the vendor. Fitted on the **train pools
   only** -- §3 law 4, the evaluation cohorts are not a place to fit anything.
3. **Exposure.** For each class ``c``, the AUC of the score
   ``sum_v P(vendor = v | texture) * prevalence(c, v)`` on held-out folds. This
   is the label-ranking power reachable through the vendor channel and nothing
   else. It equals half one's vendor-only AUC when texture recovers the vendor
   perfectly and 0.5 when texture says nothing, so it *is* the product of the two
   halves -- computed rather than approximated. The scalar product
   ``(recovery above chance) x (vendor-only AUC above 0.5)`` is printed beside it
   as the cruder cross-check that was originally asked for.

What happens to the answer
--------------------------
It replaces ``UNMEASURED`` in DM-003 §11.3 and is disclosed in the freeze report
§21 and the paper. **It does not trigger a remedy.** Kernel harmonization would
introduce a tuned transform of its own (§3 law 13) and a frozen split cannot be
rebalanced by vendor. Going looking for a fix once the number is known would be
moving the goalposts; a benchmark that reports the size of its own confound is
more useful than one that does not, and that is the whole return on this work.

Restricted output (§11): statistics, counts and distributions only.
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

from remcil.data.texture_stats import (  # noqa: E402
    DOMAINS,
    STATISTIC_NAMES,
    TEXTURE_STATS_VERSION,
)
from remcil.protocol import load_protocol_spec  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from vendor_prevalence_association import (  # noqa: E402
    CTRATE_COHORTS,
    group_auc,
    load_canonical,
    load_vendor,
)

FEATURES = [f"{d}_{s}" for d in DOMAINS for s in STATISTIC_NAMES]
N_SPLITS = 5
RANDOM_STATE = 2027  # the project seed; not tuned, not searched over


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--texture-csv", required=True, type=Path)
    parser.add_argument(
        "--half-one",
        type=Path,
        default=REPO_ROOT.parents[1]
        / "audit_workspace/wp7/vendor_prevalence_association.json",
    )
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
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedGroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    texture = pd.read_csv(args.texture_csv)
    versions = set(texture["texture_stats_version"].unique())
    if versions != {TEXTURE_STATS_VERSION}:
        raise SystemExit(
            f"sidecar carries texture stats {sorted(versions)}, this reader is "
            f"pinned to {TEXTURE_STATS_VERSION}"
        )

    rows = load_canonical(args.manifest_dir)
    vendor = load_vendor(args.metadata_dir)
    merged = rows.merge(vendor, on="reconstruction_id", how="left").merge(
        texture, on="reconstruction_id", how="inner"
    )
    train = merged[merged["pool"].str.endswith("_train")].copy()

    complete = train[FEATURES].notna().all(axis=1)
    dropped = int((~complete).sum())
    train = train[complete]
    if len(train) < N_SPLITS * 10:
        raise SystemExit(f"only {len(train)} usable train rows; nothing to fit")

    x = train[FEATURES].to_numpy(dtype=np.float64)
    y = train["vendor_family"].to_numpy()
    groups = train["patient_id"].to_numpy()
    classes = sorted(set(y))

    # 1. distribution
    distribution = {
        feature: {
            str(level): {
                "median": round(float(sub[feature].median()), 6),
                "iqr": round(
                    float(sub[feature].quantile(0.75) - sub[feature].quantile(0.25)), 6
                ),
                "n": int(len(sub)),
            }
            for level, sub in train.groupby("vendor_family")
        }
        for feature in FEATURES
    }

    # 2. separability, patient-grouped
    splitter = StratifiedGroupKFold(
        n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE
    )
    posterior = np.zeros((len(train), len(classes)), dtype=np.float64)
    predicted = np.empty(len(train), dtype=object)
    for train_idx, test_idx in splitter.split(x, y, groups):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(max_iter=2000, multi_class="multinomial"),
        )
        model.fit(x[train_idx], y[train_idx])
        order = [list(model.classes_).index(c) for c in classes]
        posterior[test_idx] = model.predict_proba(x[test_idx])[:, order]
        predicted[test_idx] = model.predict(x[test_idx])

    per_class_recall = {c: float((predicted[y == c] == c).mean()) for c in classes}
    balanced_accuracy = float(np.mean(list(per_class_recall.values())))
    ovr_auc = {
        c: group_auc(posterior[:, i], (y == c).astype(int))
        for i, c in enumerate(classes)
    }

    # 3. exposure: the vendor channel, class by class
    half_one = json.loads(args.half_one.read_text())
    prevalence = {
        entry["class"]: entry["prevalence_by_vendor"]
        for entry in half_one["label_association_vendor_family"]
    }
    vendor_only_auc = {
        entry["class"]: entry["vendor_only_auc"]
        for entry in half_one["label_association_vendor_family"]
    }
    class_names = list(load_protocol_spec(args.protocol).global_classes)
    labels = np.array(
        [[int(ch) for ch in v] for v in train["global_target_vector"]], dtype=np.int8
    )

    recovery_above_chance = balanced_accuracy - 1.0 / len(classes)
    exposure = []
    for k, name in enumerate(class_names):
        weights = np.array([prevalence[name][c] for c in classes])
        score = posterior @ weights
        channel_auc = group_auc(score, labels[:, k])
        exposure.append(
            {
                "class": name,
                "vendor_only_auc": vendor_only_auc[name],
                "texture_vendor_channel_auc": round(channel_auc, 6),
                "channel_lift": round(channel_auc - 0.5, 6),
                "vendor_only_lift": round(vendor_only_auc[name] - 0.5, 6),
                "scalar_product_crosscheck": round(
                    recovery_above_chance * (vendor_only_auc[name] - 0.5), 6
                ),
            }
        )

    report = {
        "texture_stats_version": TEXTURE_STATS_VERSION,
        "population": {
            "train_scans_with_texture": int(len(train)),
            "dropped_incomplete_statistics": dropped,
            "patients": int(train["patient_id"].nunique()),
            "cohorts_read": list(CTRATE_COHORTS),
        },
        "distribution_by_vendor": distribution,
        "separability": {
            "model": "multinomial logistic regression on 12 standardised statistics",
            "cv": f"StratifiedGroupKFold(n_splits={N_SPLITS}) grouped by patient",
            "chance_balanced_accuracy": round(1.0 / len(classes), 6),
            "balanced_accuracy": round(balanced_accuracy, 6),
            "per_class_recall": {c: round(v, 6) for c, v in per_class_recall.items()},
            "macro_ovr_auc": round(float(np.mean(list(ovr_auc.values()))), 6),
            "ovr_auc": {c: round(v, 6) for c, v in ovr_auc.items()},
        },
        "exposure": exposure,
        "summary": {
            "max_channel_auc": max(e["texture_vendor_channel_auc"] for e in exposure),
            "max_channel_auc_class": max(
                exposure, key=lambda e: e["texture_vendor_channel_auc"]
            )["class"],
            "median_channel_lift": float(
                np.median([e["channel_lift"] for e in exposure])
            ),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["separability"], indent=2))
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
