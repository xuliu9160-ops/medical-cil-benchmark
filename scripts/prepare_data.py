#!/usr/bin/env python3
"""Reconstruct frozen training manifests from authorized official metadata/images.

Uses the original pixel conversion functions from a materialized baseline
runtime. It never assigns new patients, chooses new views or changes exclusions.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import importlib.util
import json
import re
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SPLITS = REPO / "experiments/baselines/splits"


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


FROZEN = load_module("frozen_reconstruction", SPLITS.parent / "tools/rebuild_split.py")
TEMPLATES = load_module("paper_template_sources", REPO / "experiments/runtime/materialize.py")


def csv_rows(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", newline="", encoding="utf-8-sig") as handle:
        yield from csv.DictReader(handle)


def targets(values, classes):
    normalized = {key.casefold(): value for key, value in values.items()}
    if "airspace opacity" in normalized:
        normalized["lung opacity"] = normalized["airspace opacity"]
    target, observed = [], []
    for name in classes:
        value = normalized.get(name.casefold(), "")
        missing = value is None or str(value).strip().casefold() in ("", "nan", "na", "n/a", "null", "none")
        number = None if missing else float(value)
        if number not in (None, -1, 0, 1):
            raise ValueError(f"Unexpected label value for {name}: {value}")
        target.append("1" if number == 1 else "0")
        observed.append("1" if number in (0, 1) else "0")
    return "".join(target), "".join(observed)


def read_official_candidates(mimic, ct_metadata, needed, fields):
    """Keep only frozen member identities; labels remain source-specific."""
    candidates = {}
    silver = {}
    for row in csv_rows(mimic / "mimic-cxr-2.0.0-chexpert.csv.gz"):
        if row["study_id"] in silver:
            raise ValueError("Duplicate study in silver labels")
        silver[row["study_id"]] = row
    expert = {}
    for row in csv_rows(mimic / "mimic-cxr-2.1.0-test-set-labeled.csv"):
        if row["study_id"] in expert:
            raise ValueError("Duplicate study in expert labels")
        expert[row["study_id"]] = row
    for row in csv_rows(mimic / "mimic-cxr-2.0.0-metadata.csv.gz"):
        patient, study, dicom = row["subject_id"], row["study_id"], row["dicom_id"]
        item = dict(source_dataset="mimic_cxr_jpg", patient_id=patient, study_id=study,
                    dicom_id=dicom, scan_id="", reconstruction_id="",
                    raw_path=f"files/p{patient[:2]}/p{patient}/s{study}/{dicom}.jpg")
        key = FROZEN.member_key(item, fields)
        if key in needed:
            candidates[key] = dict(item, silver=silver.get(study, {}), expert=expert.get(study))
    del silver, expert
    pattern = re.compile(r"^((train|valid)_\d+)_([a-z]+)_(\d+)\.nii\.gz$")
    for split in ("train", "valid"):
        for row in csv_rows(ct_metadata / "multi_abnormality_labels" / f"{split}_predicted_labels.csv"):
            match = pattern.fullmatch(row["VolumeName"])
            if not match:
                raise ValueError("Unrecognized CT-RATE volume name")
            patient, actual_split, scan, reconstruction = match.groups()
            if actual_split != split:
                raise ValueError("CT-RATE split/file mismatch")
            scan = f"{patient}_{scan}"
            item = dict(source_dataset="ct_rate", patient_id=patient, study_id="", dicom_id="",
                        scan_id=scan, reconstruction_id=f"{scan}_{reconstruction}",
                        raw_path=f"dataset/{split}_fixed/{patient}/{scan}/{row['VolumeName']}")
            key = FROZEN.member_key(item, fields)
            if key in needed:
                if key in candidates:
                    raise ValueError("Duplicate CT-RATE identity")
                candidates[key] = dict(item, silver=row)
    missing = needed - candidates.keys()
    if missing:
        raise ValueError(f"{len(missing)} frozen members absent from official metadata; first hash: {min(missing)}")
    return candidates


class PixelCache:
    def __init__(self, runtime, cache, mimic, ct_images):
        import yaml
        self.root, self.mimic, self.ct_images = cache.resolve(), mimic, ct_images
        self.cxr = load_module("reproduction_cxr_preprocess", runtime / "scripts/wp7_build_2d_cache.py")
        self.ct = load_module("reproduction_ct_preprocess", runtime / "scripts/wp7_convert_ct.py")
        self.qc = load_module("reproduction_qc", runtime / "scripts/wp7_backfill_manifests.py")
        from remcil.data.qc_instrument import air_peak_state
        self.air_peak_state = air_peak_state
        self.spec = yaml.safe_load((runtime / "preprocessing/mimic_2d_v1.yaml").read_text())
        self.pipeline = {"mimic_cxr_jpg": self.cxr.pipeline_code_sha256(),
                         "ct_rate": self.ct.PIPELINE_CODE_SHA256}
        self.official_hashes = {}
        with (mimic / "SHA256SUMS.txt").open() as handle:
            for line in handle:
                digest, _, name = line.strip().partition(" ")
                self.official_hashes[name.strip().lstrip("*")] = digest
        self.memo = {}

    def assert_pipeline_unchanged(self):
        current = {"mimic_cxr_jpg": self.cxr.pipeline_code_sha256(),
                   "ct_rate": self.ct._pipeline_code_sha256()}
        if current != self.pipeline:
            raise ValueError("Preprocessing code changed during this build; no PREPARED receipt")

    def bind(self, key, row):
        if key in self.memo:
            return self.memo[key]
        source = row["source_dataset"]
        raw = (self.mimic if source == "mimic_cxr_jpg" else self.ct_images) / row["raw_path"]
        raw_sha = FROZEN.sha256(raw)
        if source == "mimic_cxr_jpg" and self.official_hashes.get(row["raw_path"]) != raw_sha:
            raise ValueError("MIMIC image does not match official SHA256SUMS: " + row["raw_path"])
        destination = self.root / source / key[:2] / (key + ".npy")
        sidecar = destination.with_suffix(".json")
        if destination.exists() or sidecar.exists():
            if not destination.is_file() or not sidecar.is_file():
                raise ValueError("Incomplete cache entry; inspect/remove it before retrying: " + str(destination))
            record = json.loads(sidecar.read_text())
            if (record["raw_sha256"] != raw_sha or record["pipeline_sha256"] != self.pipeline[source]
                    or FROZEN.sha256(destination) != record["processed_checksum"]):
                raise ValueError("Existing cache provenance/bytes differ: " + str(destination))
        else:
            if source == "mimic_cxr_jpg":
                record = self.cxr.convert_one(raw, destination, self.spec)
                if record["image_verdict"] != "pass":
                    raise ValueError("Degenerate included radiograph; no silent exclusion")
                record.update(qc_status="ok", hu_air_peak_qc="n/a")
            else:
                record = self.ct.convert_one(raw, destination)
                record["hu_air_peak_qc"] = self.air_peak_state(record["hu_air_peak_qc"], record.get("air_peak_as_stored"))
                if record["hu_air_peak_qc"] not in ("pass", "fail"):
                    raise ValueError("Unresolved CT QC; no silent inclusion/exclusion")
                record["qc_status"] = self.qc.qc_status_for(record, "pending")
            record.update(raw_sha256=raw_sha, pipeline_sha256=self.pipeline[source])
            sidecar.write_text(json.dumps(record, indent=2, default=lambda value: value.item()) + "\n")
        binding = {column: str(record.get(column, "")) for column in
                   ("processed_checksum", "hu_air_peak_qc", "source_spacing_mm", "body_extent_mm", "body_box_air_fraction", "qc_status")}
        binding.update(processed_path=str(destination), raw_checksum=raw_sha)
        self.memo[key] = binding
        return binding


def reconstruct_rows(header, members, profiles, candidates, cache=None):
    rows = []
    for key, profile_id in members:
        candidate = candidates[key]
        profile = profiles[profile_id]
        labels = candidate.get("expert") if profile["label_source"] == "radiologist_expert_gold" else candidate["silver"]
        if labels is None:
            raise ValueError("Frozen expert study is absent from official expert CSV")
        target, observed = targets(labels, header["target_class_names"])
        if observed != profile["source_valid_label_mask"]:
            raise ValueError("Official observed-label mask differs from frozen recipe: " + key)
        row = {column: candidate.get(column, "") for column in header["columns"]}
        row.update(profile, global_target_vector=target)
        if not row["exclusion_reason"] and row["source_dataset"] == "ct_rate":
            row["selected_reconstruction"] = row["reconstruction_id"]
        if cache is not None and not row["exclusion_reason"]:
            binding = cache.bind(key, row)
            if binding["qc_status"] != profile["qc_status"]:
                raise ValueError("Computed QC differs from frozen classification: " + key)
            row.update(binding)
        rows.append(row)
    FROZEN.validate_rows(rows, header, members, profiles, require_cache=cache is not None)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mimic", type=Path, required=True, help="MIMIC-CXR-JPG 2.1.0 release root")
    parser.add_argument("--ctrate-metadata", type=Path, required=True, help="Pinned CT-RATE root containing multi_abnormality_labels/")
    parser.add_argument("--ctrate-images", type=Path, help="Root containing dataset/train_fixed and dataset/valid_fixed")
    parser.add_argument("--runtime", type=Path, help="Materialized MD-MCIL/code/four-stage directory")
    parser.add_argument("--cache", type=Path, help="Private local pixel cache directory; verified entries can be reused")
    parser.add_argument("--output", type=Path, required=True, help="New private output directory")
    parser.add_argument("--releases", nargs="+", default=["benchmark_v0.1.1", "benchmark_v0.2.0"])
    parser.add_argument("--metadata-only", action="store_true", help="Check official membership/labels only; outputs are NOT training inputs")
    args = parser.parse_args()
    if not args.metadata_only and any(value is None for value in (args.runtime, args.cache, args.ctrate_images)):
        parser.error("Pixel preparation requires --runtime, --cache and --ctrate-images")
    if args.output.exists():
        parser.error("--output must be a new private directory")
    if args.output.resolve().is_relative_to(REPO):
        parser.error("Keep licensed data and reconstructed manifests outside the repository")
    if args.cache is not None and args.cache.resolve().is_relative_to(REPO):
        parser.error("Keep pixel caches outside the repository")
    import pyarrow as pa
    import pyarrow.parquet as pq
    index = json.loads((SPLITS / "index.json").read_text())
    entries = [entry for entry in index if Path(entry["recipe"]).parts[0] in args.releases]
    if set(args.releases) != {Path(entry["recipe"]).parts[0] for entry in entries}:
        parser.error("Unknown release; available releases are recorded in experiments/baselines/splits/index.json")
    protocols = {}
    for entry in entries:
        release = Path(entry["recipe"]).parts[0]
        original_root = Path(entry["target_manifest"]).parent.parent
        path = TEMPLATES.template_path("baselines", Path("MD-MCIL") / original_root / "protocol.json")
        if release not in protocols:
            protocols[release] = json.loads(path.read_text())
    recipes = [(entry, *FROZEN.read_recipe(SPLITS / entry["recipe"])) for entry in entries]
    fields = recipes[0][1]["key_fields"]
    if any(header["key_fields"] != fields for _, header, _, _ in recipes):
        raise ValueError("Recipe identity schemas differ")
    needed = {key for _, _, members, _ in recipes for key, _ in members}
    candidates = read_official_candidates(args.mimic, args.ctrate_metadata, needed, fields)
    # All memberships, source masks and label digests must pass before pixels are touched.
    for _, header, members, profiles in recipes:
        reconstruct_rows(header, members, profiles, candidates)
    cache = None if args.metadata_only else PixelCache(args.runtime.resolve(), args.cache, args.mimic, args.ctrate_images)
    args.output.mkdir(parents=True)
    reports = []
    for entry, header, members, profiles in recipes:
        release = Path(entry["recipe"]).parts[0]
        relative = Path(release) / "manifests" / Path(entry["target_manifest"]).name
        destination = args.output / relative
        rows = reconstruct_rows(header, members, profiles, candidates, cache)
        destination.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), destination)
        reports.append(dict(path=str(relative), **FROZEN.verify_manifest(
            destination, SPLITS / entry["recipe"], expected_original_sha=entry["original_sha256"], require_cache=cache is not None)))
        print(relative, len(rows), flush=True)
    # Bind each local protocol to verified local Parquet bytes; ontology/stages stay intact.
    for release, protocol in protocols.items():
        for name in protocol["data_binding"]["manifest_sha256"]:
            protocol["data_binding"]["manifest_sha256"][name] = FROZEN.sha256(args.output / release / "manifests" / (name + ".parquet"))
        (args.output / release / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n")
    if cache is not None:
        cache.assert_pipeline_unchanged()
    metadata_files = [args.mimic / name for name in
                      ("mimic-cxr-2.0.0-metadata.csv.gz", "mimic-cxr-2.0.0-chexpert.csv.gz", "mimic-cxr-2.1.0-test-set-labeled.csv")]
    metadata_files.extend(args.ctrate_metadata / "multi_abnormality_labels" / (split + "_predicted_labels.csv")
                          for split in ("train", "valid"))
    (args.output / "preparation.json").write_text(json.dumps({
        "status": "METADATA_ONLY_NOT_TRAINING_READY" if args.metadata_only else "PREPARED",
        "no_resampling": True, "original_parquet_bytes_claimed": False,
        "preparation_script_sha256": FROZEN.sha256(Path(__file__)),
        "metadata": [{"path": str(path.resolve()), "sha256": FROZEN.sha256(path)} for path in metadata_files],
        "pixel_pipelines": None if cache is None else cache.pipeline,
        "cache_files": 0 if cache is None else len(cache.memo), "manifests": reports}, indent=2) + "\n")
    print("METADATA_ONLY_NOT_TRAINING_READY" if args.metadata_only else "PREPARED")


if __name__ == "__main__":
    main()
