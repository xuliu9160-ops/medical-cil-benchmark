"""WP-4 -- patient-level assignment of MIMIC-CXR and CT-RATE to stages/splits.

Pure metadata: no image, no volume, no report text is read. Two outputs per
source -- a restricted per-patient assignment table (patient identifiers, so it
stays in ``audit_workspace/`` and out of the repository) and a JSON report that
contains only counts, rates and distributions (brief §11).

What this script does and, more importantly, what it deliberately does not do:

* **Assignment is per patient** (brief §3 law 3). Every study or scan of a
  patient lands in the same stage. Nothing here ever assigns a study.
* **MIMIC official splits are respected as given.** ``validate`` becomes dev,
  ``test`` becomes the locked silver test set, and only ``train`` patients are
  distributed over the three stages. The official test split is never touched
  by any selection here (law 4).
* **CT-RATE's official valid split is the locked CT test set.** Its 1,304
  patients are never used for anything else. dev is carved out of official
  train, not out of valid.
* **The stage assignment does not depend on DM-003.** CT-RATE labels are taken
  at scan level, and the script asserts that all reconstructions of a scan carry
  identical labels, so which reconstruction is canonical cannot move a patient
  between stages. That independence is a property worth having: it means a later
  change to the canonical-reconstruction rule cannot silently reshuffle the
  benchmark.
* **DM-006 is applied first, DM-008 last.** A study must survive the view rule
  to be eligible at all; the per-stage 2D pool filter then applies inside each
  stage. Applying them in the other order would report pool sizes for studies
  that are not in the benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.splitting import (  # noqa: E402
    DEV_AUGMENTED_FOLD,
    FoldSpec,
    draw_until_threshold,
    iterative_stratification,
)
from remcil.data.views import classify_view, is_frontal  # noqa: E402

SEED = 2027
STAGES = ("T0", "T1", "T2")
#: brief §WP-4: "官方 train 先划出约 10% 作 dev"
CTRATE_DEV_SHARE = 0.10
#: CheXpert-style observed states; -1 and blank are unobserved (law 1)
OBSERVED = (0.0, 1.0)
#: WP-5 revision, ruled 2026-09-07 -- the single revision §WP-5 allows. dev is
#: grown from official train until every shared 2D class clears the **≥20** dev
#: minimum on both polarities. Deliberately not the ≥50 preferred bar: raising
#: the target after seeing the counts is moving the goalposts, and the marginal
#: statistical gain of 20→50 does not pay for 2.5× as many patients taken out of
#: train, which moves every method's absolute performance.
DEV_AUGMENT_TARGET = 20
#: sentinel written into the restricted assignment table for the drawn patients
DEV_AUGMENTED = DEV_AUGMENTED_FOLD


# --------------------------------------------------------------------------
# shared helpers
# --------------------------------------------------------------------------
def patient_weight_matrix(
    frame: pd.DataFrame,
    patient_col: str,
    classes: Sequence[str],
) -> tuple[List[str], List[str], List[List[float]]]:
    """Per-patient observed positive and negative counts, one column each.

    Both polarities are balanced, not just positives, because brief §WP-5
    requires each class to have enough positives **and** enough negatives in
    every stage. Balancing only positives would let a stage end up with a class
    that is nearly all-positive, which is just as unusable.

    Unobserved values (-1, blank) contribute to neither column. That is the
    point: they are not evidence in either direction, so they must not steer the
    split (law 1).
    """
    patients = sorted(frame[patient_col].astype(str).unique())
    index = {pid: i for i, pid in enumerate(patients)}
    names: List[str] = []
    for cls in classes:
        names.extend((f"{cls}|pos", f"{cls}|neg"))
    weights = [[0.0] * len(names) for _ in patients]
    for column_offset, cls in enumerate(classes):
        values = frame[cls]
        positive = frame.loc[values == 1.0, patient_col].astype(str)
        negative = frame.loc[values == 0.0, patient_col].astype(str)
        for pid, count in positive.value_counts().items():
            weights[index[pid]][2 * column_offset] = float(count)
        for pid, count in negative.value_counts().items():
            weights[index[pid]][2 * column_offset + 1] = float(count)
    return patients, names, weights


def draw_dev_augmentation(
    train: pd.DataFrame,
    dev: pd.DataFrame,
    classes: Sequence[str],
    target: int,
    seed: int,
) -> tuple[List[str], dict]:
    """Grow dev out of official train until every 2D class clears ``target``.

    Pre-registered and **label-blind**. The draw is one seeded permutation of the
    eligible official-train patients consumed in order: a patient enters dev
    because they are next, never because of what their labels say. Drawing on
    label value would clear the counts while pulling dev's prevalence away from
    test's, which is a worse benchmark than the one it repairs.

    Stopping is evaluated on the *combined* cohort (official validate plus the
    draw) over both polarities of all five classes at once, so the size of the
    draw is a consequence of the bar rather than a number picked after seeing
    the result.

    Why this is needed at all: the CheXpert labeler emits 0 only on explicit
    negation, so Atelectasis and Lung Opacity reach dev with 8 and 15 observed
    negatives against a bar of 20. That is a property of the label source, not
    of the split, which is why no regrouping of classes can fix it and why the
    remedy has to add patients.
    """
    patients, names, weights = patient_weight_matrix(train, "subject_id", classes)
    initial = {}
    for cls in classes:
        initial[f"{cls}|pos"] = float((dev[cls] == 1.0).sum())
        initial[f"{cls}|neg"] = float((dev[cls] == 0.0).sum())
    draw = draw_until_threshold(patients, names, weights, target, seed, initial)
    return list(draw.units), {
        "target_both_polarities": target,
        "eligible_train_patients": len(patients),
        "patients_drawn": draw.count,
        "share_of_train_patients": round(draw.count / len(patients), 6),
        "draw": "single seeded permutation consumed in order; label-blind",
        "seed": seed,
        "dev_counts_before": {k: int(v) for k, v in draw.initial_totals.items()},
        "dev_counts_after": {k: int(v) for k, v in draw.totals.items()},
        "drawn_patient_sha256": hashlib.sha256(
            "\n".join(sorted(draw.units)).encode()
        ).hexdigest(),
    }


def observed_any(frame: pd.DataFrame, columns: Sequence[str]) -> pd.Series:
    """True where at least one of ``columns`` holds an observed (0 or 1) value."""
    mask = pd.Series(False, index=frame.index)
    for column in columns:
        mask |= frame[column].isin(OBSERVED)
    return mask


def digest_of_assignment(assignment: Dict[str, str]) -> str:
    """A fingerprint of the assignment that carries no identifier.

    Lets the report and the freeze report prove two runs produced the same split
    without either document containing a patient id.
    """
    payload = "\n".join(f"{key}\t{assignment[key]}" for key in sorted(assignment))
    return hashlib.sha256(payload.encode()).hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def write_assignment(path: Path, assignment: Dict[str, str], header: str) -> None:
    """Restricted output: patient identifiers. Never enters the repository."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    with tmp.open("w") as handle:
        handle.write(f"{header}\n")
        for key in sorted(assignment):
            handle.write(f"{key},{assignment[key]}\n")
    os.replace(tmp, path)


def stratification_summary(report, classes: Sequence[str]) -> dict:
    """Report-safe view of a stratification: counts and relative errors only."""
    fold, label, error = report.worst_label_relative_error()
    return {
        "seed": report.seed,
        "patients_per_fold": dict(report.units_per_fold),
        "target_patients_per_fold": {
            key: round(value, 2) for key, value in report.target_units_per_fold.items()
        },
        "positives_per_fold": {
            name: {cls: int(per_label[f"{cls}|pos"]) for cls in classes}
            for name, per_label in report.label_weight_per_fold.items()
        },
        "negatives_per_fold": {
            name: {cls: int(per_label[f"{cls}|neg"]) for cls in classes}
            for name, per_label in report.label_weight_per_fold.items()
        },
        "worst_label_relative_error": {
            "fold": fold,
            "label": label,
            "relative_error": round(error, 6),
        },
        "assignment_sha256": digest_of_assignment(report.fold_of_unit),
    }


# --------------------------------------------------------------------------
# MIMIC-CXR
# --------------------------------------------------------------------------
def build_mimic(root: Path, protocol: dict, mapping: dict, out_dir: Path) -> dict:
    expert_renames = mapping["mimic_cxr_jpg"]["expert_labels"]["class_renames"]
    shared = [
        cls
        for cls in protocol["global_classes"]
        if any(
            cls in stage["supervised_classes_by_source"]["native_2d"]
            for stage in protocol["stages"]
        )
    ]
    meta = pd.read_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz")
    split = pd.read_csv(root / "mimic-cxr-2.0.0-split.csv.gz")
    labels = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz")

    images = meta.merge(
        split[["dicom_id", "split"]], on="dicom_id", how="left", validate="1:1"
    )
    images["view_class"] = images["ViewPosition"].map(classify_view)
    images["frontal"] = images["ViewPosition"].map(is_frontal)

    # DM-006 first: a study is eligible only if it holds >= 1 frontal image.
    studies = images.groupby("study_id").agg(
        subject_id=("subject_id", "first"),
        official_split=("split", "first"),
        has_frontal=("frontal", "any"),
        n_images=("dicom_id", "size"),
    )
    eligible = studies.loc[studies["has_frontal"]].reset_index()

    labelled = eligible.merge(
        labels,
        on=["subject_id", "study_id"],
        how="left",
        validate="1:1",
        indicator="_label_row",
    )
    # Two different things, deliberately counted apart.  A study can have no
    # CheXpert row at all, or have a row whose five shared-class cells are all
    # blank.  Both leave it with no observed 2D label and therefore outside
    # every stage pool, but only the first is a data defect; the second is a
    # property of the CheXpert labeler, which emits a value only when the report
    # mentions the finding.
    no_chexpert_row = int((labelled["_label_row"] == "left_only").sum())
    all_shared_blank = int(labelled[shared].isna().all(axis=1).sum())

    train = labelled.loc[labelled["official_split"] == "train"].copy()
    dev = labelled.loc[labelled["official_split"] == "validate"]
    silver_test = labelled.loc[labelled["official_split"] == "test"]

    # WP-5 revision. Test -- all three cohorts -- is untouched; only dev, which
    # is ours to define, is grown. The draw happens **before** stratification so
    # that the stage folds are balanced over the patients that actually remain
    # in train; drawing afterwards would perturb a balance already struck.
    drawn, dev_augmentation = draw_dev_augmentation(
        train, dev, shared, DEV_AUGMENT_TARGET, SEED
    )
    drawn_set = set(drawn)
    is_drawn = train["subject_id"].astype(str).isin(drawn_set)
    dev = pd.concat([dev, train.loc[is_drawn]], ignore_index=True)
    train = train.loc[~is_drawn].copy()
    dev_augmentation["dev_studies_before"] = int(len(dev) - int(is_drawn.sum()))
    dev_augmentation["dev_studies_after"] = int(len(dev))
    dev_augmentation["train_patients_after"] = int(train["subject_id"].nunique())

    patients, names, weights = patient_weight_matrix(train, "subject_id", shared)
    report = iterative_stratification(
        patients,
        names,
        weights,
        [FoldSpec(stage, 1.0 / len(STAGES)) for stage in STAGES],
        SEED,
    )
    train["stage_id"] = train["subject_id"].astype(str).map(report.fold_of_unit)

    # DM-008 last: inside each stage, keep only studies with >= 1 observed
    # label in that stage's own native_2d supervision domain.
    pools = {}
    for stage in protocol["stages"]:
        domain = stage["supervised_classes_by_source"]["native_2d"]
        in_stage = train.loc[train["stage_id"] == stage["name"]]
        keep = observed_any(in_stage, domain)
        kept = in_stage.loc[keep]
        pools[stage["name"]] = {
            "supervision_domain": list(domain),
            "studies_assigned": int(len(in_stage)),
            "studies_in_pool": int(len(kept)),
            "studies_excluded_no_valid_label_at_stage": int((~keep).sum()),
            "patients_in_pool": int(kept["subject_id"].nunique()),
            "positives": {cls: int((kept[cls] == 1.0).sum()) for cls in domain},
            "negatives": {cls: int((kept[cls] == 0.0).sum()) for cls in domain},
        }

    # The expert set is restricted to the official test split (label_mapping.yaml
    # `official_split_composition`, accepted 2026-09-06) and then, because DM-006
    # Option 1 applies the view rule to every split, to studies that survive it.
    expert = pd.read_csv(root / "mimic-cxr-2.1.0-test-set-labeled.csv")
    expert = expert.rename(columns=expert_renames)
    expert["official_split"] = (
        expert["study_id"].map(studies["official_split"]).fillna("<absent>")
    )
    expert["has_frontal"] = expert["study_id"].map(studies["has_frontal"]).eq(True)
    expert["subject_id"] = expert["study_id"].map(studies["subject_id"])
    in_official_test = expert["official_split"] == "test"
    expert_test = expert.loc[in_official_test & expert["has_frontal"]]
    expert_test_patients = set(expert_test["subject_id"].dropna().astype(int))

    assignment = dict(report.fold_of_unit)
    for patient in drawn:
        assignment[patient] = DEV_AUGMENTED
    write_assignment(
        out_dir / "mimic_patient_stage_assignment.csv",
        assignment,
        "subject_id,stage_id",
    )
    return {
        "shared_2d_classes": shared,
        "dev_augmentation": dev_augmentation,
        "view_rule": {
            "studies_total": int(len(studies)),
            "studies_eligible": int(len(eligible)),
            "studies_dropped_no_frontal": int((~studies["has_frontal"]).sum()),
        },
        "studies_with_no_chexpert_row": no_chexpert_row,
        "studies_with_all_five_shared_labels_blank": all_shared_blank,
        "four_state_counts_by_cohort": {
            name: {
                cls: {
                    "positive": int((frame[cls] == 1.0).sum()),
                    "negative": int((frame[cls] == 0.0).sum()),
                    "uncertain": int((frame[cls] == -1.0).sum()),
                    "blank": int(frame[cls].isna().sum()),
                }
                for cls in shared
            }
            for name, frame in (
                ("train_all_stages", train),
                ("dev", dev),
                ("silver_test", silver_test),
            )
        },
        "expert_four_state_counts": {
            cls: {
                "positive": int((expert_test[cls] == 1.0).sum()),
                "negative": int((expert_test[cls] == 0.0).sum()),
                "uncertain": int((expert_test[cls] == -1.0).sum()),
                "blank": int(expert_test[cls].isna().sum()),
            }
            for cls in shared
            if cls in expert_test.columns
        },
        "cohorts": {
            "train_studies": int(len(train)),
            "train_patients": int(train["subject_id"].nunique()),
            "dev_studies": int(len(dev)),
            "dev_patients": int(dev["subject_id"].nunique()),
            "silver_test_studies": int(len(silver_test)),
            "silver_test_patients": int(silver_test["subject_id"].nunique()),
            "expert_test_studies": int(len(expert_test)),
            "expert_test_patients": len(expert_test_patients),
            "expert_in_official_test_before_view_rule": int(in_official_test.sum()),
            "expert_excluded_outside_official_test": int(
                (expert["official_split"] == "validate").sum()
            ),
            "expert_excluded_absent_from_metadata": int(
                (expert["official_split"] == "<absent>").sum()
            ),
            "expert_excluded_by_view_rule": int(
                (in_official_test & ~expert["has_frontal"]).sum()
            ),
        },
        # The view rule is applied to every split, so it can remove a patient
        # from a locked split entirely.  That has to be visible, not inferred
        # from a shrinking count.
        "patients_lost_entirely_to_view_rule": {
            str(name): int(
                studies.loc[studies["official_split"] == name, "subject_id"].nunique()
                - eligible.loc[
                    eligible["official_split"] == name, "subject_id"
                ].nunique()
            )
            for name in ("train", "validate", "test")
        },
        "patients_before_view_rule": {
            str(name): int(
                studies.loc[studies["official_split"] == name, "subject_id"].nunique()
            )
            for name in ("train", "validate", "test")
        },
        "stratification": stratification_summary(report, shared),
        "stage_pools_after_dm008": pools,
        "leakage": {
            "train_dev_patient_overlap": len(
                set(train["subject_id"]) & set(dev["subject_id"])
            ),
            "train_silver_test_patient_overlap": len(
                set(train["subject_id"]) & set(silver_test["subject_id"])
            ),
            "dev_silver_test_patient_overlap": len(
                set(dev["subject_id"]) & set(silver_test["subject_id"])
            ),
            "train_expert_test_patient_overlap": len(
                set(train["subject_id"]) & expert_test_patients
            ),
            "dev_expert_test_patient_overlap": len(
                set(dev["subject_id"]) & expert_test_patients
            ),
            "expert_test_patients_not_in_silver_test": len(
                expert_test_patients - set(silver_test["subject_id"])
            ),
            "stage_pair_patient_overlap": {
                f"{a}|{b}": len(
                    set(train.loc[train["stage_id"] == a, "subject_id"])
                    & set(train.loc[train["stage_id"] == b, "subject_id"])
                )
                for i, a in enumerate(STAGES)
                for b in STAGES[i + 1 :]
            },
        },
    }


# --------------------------------------------------------------------------
# CT-RATE
# --------------------------------------------------------------------------
def build_ctrate(meta_root: Path, protocol: dict, mapping: dict, out_dir: Path) -> dict:
    renames = mapping["ct_rate"]["silver_labels"]["class_renames"]
    classes = list(protocol["global_classes"])

    frames = []
    for split, filename in (
        ("train", "train_predicted_labels.csv"),
        ("valid", "valid_predicted_labels.csv"),
    ):
        frame = pd.read_csv(meta_root / "multi_abnormality_labels" / filename)
        frame = frame.rename(columns=renames)
        parts = frame["VolumeName"].str.extract(
            r"^(?P<prefix>[a-z]+)_(?P<pid>\d+)_(?P<scan>[a-z]+)_(?P<rec>\d+)\.nii\.gz$"
        )
        if parts.isna().any().any():
            raise SystemExit("unparsable VolumeName; refusing to guess")
        frame["official_split"] = split
        frame["patient_id"] = parts["prefix"] + "_" + parts["pid"]
        frame["scan_id"] = frame["patient_id"] + "_" + parts["scan"]
        frame["reconstruction_id"] = frame["scan_id"] + "_" + parts["rec"]
        frames.append(frame)
    recons = pd.concat(frames, ignore_index=True)

    # Law 2: the sample unit is the scan. Collapsing reconstructions to scans is
    # only legitimate if they agree, so that is asserted rather than assumed --
    # and it is what makes the split independent of DM-003.
    disagreeing = 0
    grouped = recons.groupby("scan_id")[classes]
    spread = grouped.max() - grouped.min()
    disagreeing = int((spread != 0).any(axis=1).sum())
    if disagreeing:
        raise SystemExit(
            f"{disagreeing} scans have reconstructions with disagreeing labels; "
            "scan-level collapse is not valid and the split must not proceed"
        )
    scans = grouped.max()
    scans["patient_id"] = recons.groupby("scan_id")["patient_id"].first()
    scans["official_split"] = recons.groupby("scan_id")["official_split"].first()

    train = scans.loc[scans["official_split"] == "train"].copy()
    locked_test = scans.loc[scans["official_split"] == "valid"]

    patients, names, weights = patient_weight_matrix(train, "patient_id", classes)
    per_stage = (1.0 - CTRATE_DEV_SHARE) / len(STAGES)
    report = iterative_stratification(
        patients,
        names,
        weights,
        [FoldSpec("dev", CTRATE_DEV_SHARE)]
        + [FoldSpec(stage, per_stage) for stage in STAGES],
        SEED,
    )
    train["fold"] = train["patient_id"].astype(str).map(report.fold_of_unit)

    pools = {}
    for stage in protocol["stages"]:
        domain = stage["supervised_classes_by_source"]["native_3d"]
        in_stage = train.loc[train["fold"] == stage["name"]]
        pools[stage["name"]] = {
            "supervision_domain": list(domain),
            "scans": int(len(in_stage)),
            "patients": int(in_stage["patient_id"].nunique()),
            "reconstructions": int(
                recons.loc[recons["scan_id"].isin(in_stage.index)].shape[0]
            ),
            "positives": {cls: int(in_stage[cls].sum()) for cls in domain},
            "negatives": {cls: int((1 - in_stage[cls]).sum()) for cls in domain},
        }

    dev = train.loc[train["fold"] == "dev"]
    scan_counts = {
        name: {
            cls: {
                "positive": int(frame[cls].sum()),
                "negative": int((1 - frame[cls]).sum()),
            }
            for cls in classes
        }
        for name, frame in (("dev", dev), ("locked_test", locked_test))
    }
    write_assignment(
        out_dir / "ctrate_patient_fold_assignment.csv",
        report.fold_of_unit,
        "patient_id,fold",
    )
    fold_patients = {
        name: set(train.loc[train["fold"] == name, "patient_id"])
        for name in ("dev",) + STAGES
    }
    return {
        "label_value_domain": [0, 1],
        "label_note": (
            "CT-RATE silver labels are fully observed: no -1 and no blank in "
            "either split, so the 3D valid-label mask is all-ones inside each "
            "stage's supervision domain."
        ),
        "scans_with_disagreeing_reconstruction_labels": disagreeing,
        "cohorts": {
            "train_scans": int(len(train)),
            "train_patients": int(train["patient_id"].nunique()),
            "dev_scans": int(len(dev)),
            "dev_patients": int(dev["patient_id"].nunique()),
            "locked_test_scans": int(len(locked_test)),
            "locked_test_patients": int(locked_test["patient_id"].nunique()),
            "locked_test_reconstructions": int(
                (recons["official_split"] == "valid").sum()
            ),
        },
        "stratification": stratification_summary(report, classes),
        "stage_pools": pools,
        "scan_counts_by_cohort": scan_counts,
        "leakage": {
            "train_locked_test_patient_overlap": len(
                set(train["patient_id"]) & set(locked_test["patient_id"])
            ),
            "fold_pair_patient_overlap": {
                f"{a}|{b}": len(fold_patients[a] & fold_patients[b])
                for i, a in enumerate(("dev",) + STAGES)
                for b in (("dev",) + STAGES)[i + 1 :]
            },
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic-root", required=True, type=Path)
    parser.add_argument("--ctrate-metadata", required=True, type=Path)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--label-mapping", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    mapping = yaml.safe_load(args.label_mapping.read_text())

    payload = {
        "generated_by": "scripts/build_patient_splits.py",
        "seed": SEED,
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "mimic_cxr_jpg": build_mimic(args.mimic_root, protocol, mapping, args.out_dir),
        "ct_rate": build_ctrate(args.ctrate_metadata, protocol, mapping, args.out_dir),
    }
    write_json(args.out_dir / "wp4_split_report.json", payload)
    print(f"wrote {args.out_dir / 'wp4_split_report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
