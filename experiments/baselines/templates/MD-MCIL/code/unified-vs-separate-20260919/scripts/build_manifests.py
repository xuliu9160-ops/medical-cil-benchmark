"""WP-6 -- build the benchmark manifests. Metadata only; no pixel is read.

Parquet is authoritative; the CSV alongside it is a human-readable summary and
is never the file a run loads. Both are written by temp file + atomic rename,
and both are hashed so that `remcil.data.manifest.freeze_binding` can bind the
protocol to exactly these bytes.

Row units and the no-deletion rule (§7.1). One row per **image** on the 2D side
and per **reconstruction** on the 3D side. A row is in the benchmark iff its
``exclusion_reason`` is empty; images and reconstructions that lost their
selection are kept with a reason rather than dropped. Studies and scans that are
excluded outright -- no frontal view at all, no observed label at the stage --
go to a per-source exclusion ledger, which is hashed and reported but is not a
manifest any run reads.

Deferred columns. ``processed_path``, ``preprocessing_id`` and
``processed_checksum`` are written empty; WP-7 backfills them. ``raw_checksum``
is filled for MIMIC from the release's own ``SHA256SUMS.txt`` and left empty for
CT-RATE, whose volumes are still downloading -- an empty checksum is a visible
gap, whereas a fabricated one would not be.

Immediately after building, patient-level leakage detection runs and **raises**
on any overlap. A build that finished is not a build that is correct (§3 law 10).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from remcil.data.leakage import assert_no_patient_leakage  # noqa: E402
from remcil.data.expert_labels import apply_expert_labels  # noqa: E402
from remcil.data.manifest_schema import (  # noqa: E402
    MANIFEST_COLUMNS,
    encode_bits,
    encode_observed,
    encode_target,
    intersect_bits,
    validate_bit_widths,
    validate_columns,
)
from remcil.data.reconstruction import (  # noqa: E402
    NON_CHEST_REASON,
    NOT_CANONICAL_REASON,
    canonical_reconstruction_key,
    parse_volume_name,
)
from remcil.data.splitting import DEV_AUGMENTED_FOLD as DEV_AUGMENTED  # noqa: E402
from remcil.data.views import (  # noqa: E402
    NON_FRONTAL_REASON,
    VIEW_UNKNOWN,
    VIEW_UNKNOWN_REASON,
    canonical_frontal_key,
    classify_view,
    is_frontal,
)
from remcil.data.views import (
    NOT_CANONICAL_REASON as NOT_CANONICAL_VIEW_REASON,
)

BENCHMARK_VERSION = "0.1.0"
MIMIC_SOURCE_VERSION = "mimic-cxr-jpg-2.1.0"
STAGES = ("T0", "T1", "T2")
NO_VALID_LABEL_REASON = "no_valid_label_at_stage"
NO_FRONTAL_REASON = "study_has_no_frontal_view"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(frame: pd.DataFrame, base: Path) -> dict:
    """Write Parquet (authoritative) plus a CSV summary; return their digests."""
    validate_columns(list(frame.columns))
    base.parent.mkdir(parents=True, exist_ok=True)
    out = {}
    for suffix, writer in (
        (".parquet", lambda f, p: f.to_parquet(p, index=False)),
        (".csv", lambda f, p: f.to_csv(p, index=False)),
    ):
        final = base.with_suffix(suffix)
        tmp = final.with_suffix(suffix + ".part")
        writer(frame, tmp)
        os.replace(tmp, final)
        out[suffix.lstrip(".")] = {
            "path": str(final),
            "sha256": sha256_file(final),
            "rows": int(len(frame)),
            "bytes": final.stat().st_size,
        }
    return out


def load_mimic_checksums(root: Path) -> Dict[str, str]:
    """``files/...jpg -> sha256`` from the release's own SHA256SUMS.txt."""
    checksums: Dict[str, str] = {}
    with (root / "SHA256SUMS.txt").open() as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            digest, _, name = line.partition(" ")
            checksums[name.strip()] = digest
    return checksums


# --------------------------------------------------------------------------
def build_mimic_rows(
    root: Path,
    protocol: dict,
    mapping: dict,
    assignment: Dict[str, str],
    defects: Dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """All MIMIC rows, tagged with cohort, stage and exclusion reason."""
    classes = list(protocol["global_classes"])
    shared = list(mapping["shared_classes"])
    label_version = str(mapping["label_version"])
    shared_bits = encode_bits(cls in shared for cls in classes)

    meta = pd.read_csv(root / "mimic-cxr-2.0.0-metadata.csv.gz")
    split = pd.read_csv(root / "mimic-cxr-2.0.0-split.csv.gz")
    labels = pd.read_csv(root / "mimic-cxr-2.0.0-chexpert.csv.gz")
    checksums = load_mimic_checksums(root)

    images = meta.merge(
        split[["dicom_id", "split"]], on="dicom_id", how="left", validate="1:1"
    )
    images["view_class"] = images["ViewPosition"].map(classify_view)
    images["frontal"] = images["ViewPosition"].map(is_frontal)

    study_has_frontal = images.groupby("study_id")["frontal"].any()

    # Canonical frontal per study, by the DM-006 sub-rule.
    frontal = images.loc[images["frontal"], ["study_id", "dicom_id", "view_class"]]
    frontal = frontal.assign(
        _key=[
            canonical_frontal_key(view, dicom)
            for view, dicom in zip(
                frontal["view_class"], frontal["dicom_id"], strict=True
            )
        ]
    ).sort_values(["study_id", "_key"])
    canonical = frontal.groupby("study_id").first()

    label_lookup = labels.set_index("study_id")[shared].to_dict("index")

    rows: List[dict] = []
    excluded: List[dict] = []
    for image in images.itertuples(index=False):
        study = image.study_id
        keeps_study = bool(study_has_frontal.get(study, False))
        values = label_lookup.get(study, {})
        target = encode_target(values, classes)
        observed = encode_observed(values, classes)
        official = "" if pd.isna(image.split) else str(image.split)
        patient = str(image.subject_id)
        selected = canonical["dicom_id"].get(study, "")
        row = {
            "benchmark_version": BENCHMARK_VERSION,
            "protocol_id": protocol["protocol_id"],
            "source_dataset": "mimic_cxr_jpg",
            "source_version": MIMIC_SOURCE_VERSION,
            "native_dimension": 2,
            "patient_id": patient,
            "study_id": str(study),
            "dicom_id": str(image.dicom_id),
            "scan_id": "",
            "reconstruction_id": "",
            "raw_path": "",
            "processed_path": "",
            "official_split": official,
            "benchmark_split": "",
            "stage_id": "",
            "global_target_vector": target,
            "source_valid_label_mask": observed,
            "introduced_label_mask": "0" * len(classes),
            "train_supervision_mask": "0" * len(classes),
            "shared_class_mask": shared_bits,
            "label_source": "chexpert_labeler_silver",
            "label_version": label_version,
            "selected_view": str(canonical["view_class"].get(study, "")),
            "selected_reconstruction": "",
            "qc_status": "pending",
            "exclusion_reason": "",
            "preprocessing_id": "",
            "raw_checksum": "",
            "processed_checksum": "",
            "hu_air_peak_qc": "n/a",
            "source_spacing_mm": "",
            "body_extent_mm": "",
        }
        relative = f"files/p{patient[:2]}/p{patient}/s{study}/{image.dicom_id}.jpg"
        row["raw_path"] = relative
        row["raw_checksum"] = checksums.get(relative, "")
        # A file that is absent or fails its official digest is a known defect,
        # not an excluded sample: the release's own SHA256SUMS says what the file
        # should be, so these are repairable by re-fetching and must come back
        # when they are. Marking them in `qc_status` rather than
        # `exclusion_reason` is the difference between "broken, pending repair"
        # and "not part of the benchmark" -- and it is what lets the WP-8 gate
        # refuse to start a formal run while any included row is still marked.
        row["qc_status"] = defects.get(relative, "pending")
        if not keeps_study:
            row["exclusion_reason"] = NO_FRONTAL_REASON
            excluded.append(row)
            continue
        if str(image.dicom_id) != str(selected):
            row["exclusion_reason"] = (
                NOT_CANONICAL_VIEW_REASON
                if image.frontal
                else (
                    VIEW_UNKNOWN_REASON
                    if image.view_class == VIEW_UNKNOWN
                    else NON_FRONTAL_REASON
                )
            )
        rows.append(row)

    frame = pd.DataFrame(rows)
    frame["benchmark_split"] = (
        frame["official_split"]
        .map({"train": "train", "validate": "dev", "test": "test"})
        .fillna("")
    )
    frame["stage_id"] = frame["patient_id"].map(assignment).fillna("")
    # WP-5 revision: official-train patients drawn into dev carry the sentinel
    # stage id. They become dev, and dev is stage-independent (DM-008 §7), so
    # the stage id is cleared rather than kept -- a dev row with a stage on it
    # would be the first step back towards a stage-dependent evaluation cohort.
    augmented = frame["stage_id"] == DEV_AUGMENTED
    frame.loc[augmented, "benchmark_split"] = "dev"
    frame.loc[augmented, "stage_id"] = ""
    return frame, pd.DataFrame(excluded)


def read_defect_list(path: Path, status: str) -> Dict[str, str]:
    """Restricted input: a list of raw paths that failed a physical check."""
    if not path.exists():
        raise SystemExit(
            f"{path} is missing; the QC defect lists are required inputs, "
            "because building without them would mark 82 known-bad files 'pending'"
        )
    return {
        line.strip(): status for line in path.read_text().splitlines() if line.strip()
    }


def build_ctrate_rows(
    meta_root: Path,
    protocol: dict,
    mapping: dict,
    assignment: Dict[str, str],
    revision: str,
) -> pd.DataFrame:
    classes = list(protocol["global_classes"])
    shared = list(mapping["shared_classes"])
    renames = mapping["ct_rate"]["silver_labels"]["class_renames"]
    label_version = str(mapping["label_version"])
    shared_bits = encode_bits(cls in shared for cls in classes)

    frames = []
    for split, label_file, meta_file, no_chest_file in (
        (
            "train",
            "train_predicted_labels.csv",
            "train_metadata.csv",
            "no_chest_train.txt",
        ),
        (
            "valid",
            "valid_predicted_labels.csv",
            "validation_metadata.csv",
            "no_chest_valid.txt",
        ),
    ):
        labels = pd.read_csv(
            meta_root / "multi_abnormality_labels" / label_file
        ).rename(columns=renames)
        meta = pd.read_csv(meta_root / "metadata" / meta_file)[
            ["VolumeName", "ConvolutionKernel"]
        ]
        merged = labels.merge(meta, on="VolumeName", how="left", validate="1:1")
        # The no_chest listings hold full relative paths while VolumeName holds
        # only the basename, so compare basenames.
        listing = meta_root / "metadata" / no_chest_file
        no_chest = {
            line.strip().rsplit("/", 1)[-1]
            for line in listing.read_text().splitlines()
            if line.strip()
        }
        merged["official_split"] = split
        merged["_no_chest"] = merged["VolumeName"].isin(no_chest)
        frames.append(merged)
    recons = pd.concat(frames, ignore_index=True)

    parsed = [parse_volume_name(name) for name in recons["VolumeName"]]
    recons["patient_id"] = [item[0] for item in parsed]
    recons["scan_id"] = [item[1] for item in parsed]
    recons["reconstruction_id"] = [item[2] for item in parsed]
    recons["_key"] = [
        canonical_reconstruction_key(kernel, name)
        for kernel, name in zip(
            recons["ConvolutionKernel"], recons["VolumeName"], strict=True
        )
    ]
    # Non-chest reconstructions must not be able to win their scan's selection.
    eligible = recons.loc[~recons["_no_chest"]].sort_values(["scan_id", "_key"])
    canonical = eligible.groupby("scan_id")["reconstruction_id"].first()

    rows: List[dict] = []
    # Records rather than itertuples: `itertuples` mangles column names that
    # contain a space into positional `_1`, `_2` placeholders, and 12 of the 18
    # class columns contain a space.
    for recon in recons.to_dict("records"):
        values = {cls: recon[cls] for cls in classes}
        chosen = canonical.get(recon["scan_id"], "")
        row = {
            "benchmark_version": BENCHMARK_VERSION,
            "protocol_id": protocol["protocol_id"],
            "source_dataset": "ct_rate",
            "source_version": f"fixed-v2@{revision}",
            "native_dimension": 3,
            "patient_id": recon["patient_id"],
            "study_id": "",
            "dicom_id": "",
            "scan_id": recon["scan_id"],
            "reconstruction_id": recon["reconstruction_id"],
            "raw_path": (
                f"dataset/{recon['official_split']}_fixed/"
                f"{recon['patient_id']}/{recon['scan_id']}/{recon['VolumeName']}"
            ),
            "processed_path": "",
            "official_split": recon["official_split"],
            "benchmark_split": "",
            "stage_id": "",
            "global_target_vector": encode_target(values, classes),
            "source_valid_label_mask": encode_observed(values, classes),
            "introduced_label_mask": "0" * len(classes),
            "train_supervision_mask": "0" * len(classes),
            "shared_class_mask": shared_bits,
            "label_source": "ctrate_report_silver",
            "label_version": label_version,
            "selected_view": "",
            "selected_reconstruction": str(chosen),
            "qc_status": "pending",
            "exclusion_reason": "",
            "preprocessing_id": "",
            "raw_checksum": "",
            "processed_checksum": "",
            "hu_air_peak_qc": "",
            "source_spacing_mm": "",
            "body_extent_mm": "",
        }
        if recon["_no_chest"]:
            row["exclusion_reason"] = NON_CHEST_REASON
        elif recon["reconstruction_id"] != chosen:
            row["exclusion_reason"] = NOT_CANONICAL_REASON
        rows.append(row)

    frame = pd.DataFrame(rows)
    fold = frame["patient_id"].map(assignment).fillna("")
    frame["stage_id"] = fold.where(fold.isin(STAGES), "")
    frame["benchmark_split"] = [
        "test" if split == "valid" else ("dev" if assigned == "dev" else "train")
        for split, assigned in zip(frame["official_split"], fold, strict=True)
    ]
    return frame


# --------------------------------------------------------------------------
def stage_masks(protocol: dict, stage_name: str, source: str) -> tuple[str, str]:
    """``(introduced_label_mask, supervision_domain_mask)`` for one stage."""
    classes = list(protocol["global_classes"])
    stage = next(s for s in protocol["stages"] if s["name"] == stage_name)
    introduced = encode_bits(cls in stage["introduced_classes"] for cls in classes)
    domain = encode_bits(
        cls in stage["supervised_classes_by_source"][source] for cls in classes
    )
    return introduced, domain


def emit(
    frame: pd.DataFrame,
    protocol: dict,
    source: str,
    stage_name: str,
    out_base: Path,
    apply_pool_filter: bool,
) -> dict:
    """Stamp one cohort with its stage masks, filter, and write it."""
    introduced, domain = stage_masks(protocol, stage_name, source)
    frame = frame.copy()
    frame["stage_id"] = stage_name
    frame["introduced_label_mask"] = introduced
    if apply_pool_filter:
        frame["train_supervision_mask"] = [
            intersect_bits(observed, domain)
            for observed in frame["source_valid_label_mask"]
        ]
        # DM-008: a study with no observed label in this stage's own 2D/3D
        # supervision domain contributes a gradient of exactly zero, so it is
        # excluded here rather than burning a forward pass.
        degenerate = frame["train_supervision_mask"].str.count("1") == 0
        included = frame["exclusion_reason"] == ""
        frame.loc[degenerate & included, "exclusion_reason"] = NO_VALID_LABEL_REASON
    else:
        # No loss is taken on dev or test, so the training-supervision mask is
        # all zeros there.  The *evaluation* mask is source_valid_label_mask
        # intersected with the cumulative seen-class set, which is derivable
        # from the protocol and is deliberately not duplicated into a column
        # where it could disagree with the protocol.
        frame["train_supervision_mask"] = "0" * len(protocol["global_classes"])
    validate_bit_widths(frame.to_dict("records"), len(protocol["global_classes"]))
    return write_manifest(frame[list(MANIFEST_COLUMNS)], out_base)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic-root", required=True, type=Path)
    parser.add_argument("--ctrate-metadata", required=True, type=Path)
    parser.add_argument("--ctrate-revision", required=True)
    parser.add_argument("--protocol", required=True, type=Path)
    parser.add_argument("--label-mapping", required=True, type=Path)
    parser.add_argument("--assignments", required=True, type=Path)
    parser.add_argument("--absent-paths", required=True, type=Path)
    parser.add_argument("--mismatched-paths", required=True, type=Path)
    parser.add_argument("--out-dir", required=True, type=Path)
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args()

    protocol = json.loads(args.protocol.read_text())
    mapping = yaml.safe_load(args.label_mapping.read_text())

    def read_assignment(path: Path) -> Dict[str, str]:
        frame = pd.read_csv(path, dtype=str)
        return dict(zip(frame.iloc[:, 0], frame.iloc[:, 1], strict=True))

    defects = {
        **read_defect_list(args.absent_paths, "file_absent"),
        **read_defect_list(args.mismatched_paths, "checksum_mismatch"),
    }
    mimic_assignment = read_assignment(
        args.assignments / "mimic_patient_stage_assignment.csv"
    )
    ctrate_assignment = read_assignment(
        args.assignments / "ctrate_patient_fold_assignment.csv"
    )

    mimic, mimic_excluded = build_mimic_rows(
        args.mimic_root, protocol, mapping, mimic_assignment, defects
    )
    ctrate = build_ctrate_rows(
        args.ctrate_metadata,
        protocol,
        mapping,
        ctrate_assignment,
        args.ctrate_revision,
    )

    written: Dict[str, dict] = {}
    cohorts: Dict[str, set] = {}

    for stage in STAGES:
        pool = mimic.loc[
            (mimic["benchmark_split"] == "train") & (mimic["stage_id"] == stage)
        ]
        written[f"mimic_{stage.lower()}_train"] = emit(
            pool,
            protocol,
            "native_2d",
            stage,
            args.out_dir / f"mimic_{stage.lower()}_train",
            True,
        )
        cohorts[f"mimic_{stage.lower()}_train"] = set(pool["patient_id"])

        dev = mimic.loc[mimic["benchmark_split"] == "dev"]
        written[f"mimic_{stage.lower()}_dev"] = emit(
            dev,
            protocol,
            "native_2d",
            stage,
            args.out_dir / f"mimic_{stage.lower()}_dev",
            False,
        )
        cohorts["mimic_dev"] = set(dev["patient_id"])

        ct_pool = ctrate.loc[
            (ctrate["benchmark_split"] == "train") & (ctrate["stage_id"] == stage)
        ]
        written[f"ctrate_{stage.lower()}_train"] = emit(
            ct_pool,
            protocol,
            "native_3d",
            stage,
            args.out_dir / f"ctrate_{stage.lower()}_train",
            True,
        )
        cohorts[f"ctrate_{stage.lower()}_train"] = set(ct_pool["patient_id"])

        ct_dev = ctrate.loc[ctrate["benchmark_split"] == "dev"]
        written[f"ctrate_{stage.lower()}_dev"] = emit(
            ct_dev,
            protocol,
            "native_3d",
            stage,
            args.out_dir / f"ctrate_{stage.lower()}_dev",
            False,
        )
        cohorts["ctrate_dev"] = set(ct_dev["patient_id"])

    silver = mimic.loc[mimic["benchmark_split"] == "test"]
    written["mimic_silver_test"] = emit(
        silver,
        protocol,
        "native_2d",
        "T2",
        args.out_dir / "mimic_silver_test",
        False,
    )
    cohorts["mimic_silver_test"] = set(silver["patient_id"])

    expert_ids = expert_study_ids(args.mimic_root, mapping, silver)
    expert = silver.loc[silver["study_id"].isin(expert_ids)].copy()
    expert = apply_expert_labels(
        expert, args.mimic_root / mapping["mimic_cxr_jpg"]["expert_labels"]["file"],
        mapping, protocol["global_classes"], label_version=mapping["label_version"],
    )
    written["mimic_expert_test"] = emit(
        expert,
        protocol,
        "native_2d",
        "T2",
        args.out_dir / "mimic_expert_test",
        False,
    )
    cohorts["mimic_expert_test"] = set(expert["patient_id"])

    ct_test = ctrate.loc[ctrate["benchmark_split"] == "test"]
    written["ctrate_test"] = emit(
        ct_test,
        protocol,
        "native_3d",
        "T2",
        args.out_dir / "ctrate_test",
        False,
    )
    cohorts["ctrate_test"] = set(ct_test["patient_id"])

    written["_ledger_mimic_excluded"] = write_manifest(
        mimic_excluded[list(MANIFEST_COLUMNS)],
        args.out_dir / "_ledger_mimic_excluded",
    )

    # The three per-stage dev manifests are the same patients by design
    # (DM-008 §7), and mimic_expert_test is a subset of mimic_silver_test, so
    # those pairs are excluded from the sweep by name rather than by silence.
    names = sorted(cohorts)
    pairs = [
        (left, right)
        for i, left in enumerate(names)
        for right in names[i + 1 :]
        if not (left == "mimic_expert_test" and right == "mimic_silver_test")
        and not (left == "mimic_silver_test" and right == "mimic_expert_test")
    ]
    leakage = assert_no_patient_leakage(cohorts, pairs)

    defects_in_cohorts: Dict[str, int] = {}
    for name in sorted(written):
        if name.startswith("_ledger"):
            continue
        frame = pd.read_parquet(
            args.out_dir / f"{name}.parquet",
            columns=["qc_status", "exclusion_reason"],
        )
        frame = frame.loc[frame["exclusion_reason"] == ""]
        for status, count in frame["qc_status"].value_counts().items():
            if status != "pending":
                defects_in_cohorts[f"{name}|{status}"] = int(count)

    # DM-008 §7 requires the three per-stage dev manifests to hold identical
    # rows -- they differ only in `stage_id` and `introduced_label_mask`.  If
    # they ever diverged, every cross-stage metric would mix a model change with
    # a cohort change, so this is an assertion and not a report line.
    for source, key in (("mimic", "dicom_id"), ("ctrate", "reconstruction_id")):
        row_sets = [
            set(
                pd.read_parquet(
                    args.out_dir / f"{source}_{stage.lower()}_dev.parquet",
                    columns=[key],
                )[key]
            )
            for stage in STAGES
        ]
        if not row_sets[0] == row_sets[1] == row_sets[2]:
            raise SystemExit(
                f"{source} dev manifests differ across stages; dev must be "
                "stage-independent (DM-008 §7)"
            )
    if not cohorts["mimic_expert_test"] <= cohorts["mimic_silver_test"]:
        raise SystemExit(
            "mimic_expert_test is not a subset of mimic_silver_test; the "
            "restriction to the official test split did not hold"
        )

    payload = {
        "generated_by": "scripts/build_manifests.py",
        "benchmark_version": BENCHMARK_VERSION,
        "protocol_id": protocol["protocol_id"],
        "protocol_version": protocol["protocol_version"],
        "columns": list(MANIFEST_COLUMNS),
        "deferred_columns_left_empty": [
            "processed_path",
            "preprocessing_id",
            "processed_checksum",
            "raw_checksum (ct_rate only, volumes still downloading)",
            "hu_air_peak_qc (3D rows; 2D rows carry n/a)",
            "source_spacing_mm (3D rows)",
            "body_extent_mm (3D rows)",
        ],
        "qc_status_counts": {
            source: frame["qc_status"].value_counts().to_dict()
            for source, frame in (("mimic_cxr_jpg", mimic), ("ct_rate", ctrate))
        },
        # The number that matters for §WP-8: files a formal run would actually
        # open. Counting defects on the unified frame instead reports 53, which
        # includes studies no emitted cohort contains -- a bigger, scarier and
        # less actionable number.
        "qc_defects_a_formal_run_would_open": defects_in_cohorts,
        "manifests": written,
        "leakage": leakage.to_dict(),
        "expert_subset_of_silver_test": bool(
            cohorts["mimic_expert_test"] <= cohorts["mimic_silver_test"]
        ),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.report.with_suffix(args.report.suffix + ".part")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, args.report)
    print(f"wrote {len(written)} manifest pairs; leakage clean={leakage.clean}")
    print(f"report: {args.report}")
    return 0


def expert_study_ids(root: Path, mapping: dict, silver: pd.DataFrame) -> set:
    """Expert study ids restricted to the official test split and the view rule.

    The restriction is applied by intersecting with the already-filtered silver
    test cohort, so the two cohorts cannot drift apart: an expert study that the
    view rule dropped is absent from ``silver`` and therefore absent here.
    """
    expert = pd.read_csv(root / "mimic-cxr-2.1.0-test-set-labeled.csv")
    return set(expert["study_id"].astype(str)) & set(silver["study_id"])


if __name__ == "__main__":
    raise SystemExit(main())
