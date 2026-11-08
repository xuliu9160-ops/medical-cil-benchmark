"""Official external cohorts and original pixel transforms, without server state.

The output is private. No model is loaded and no predictions are generated here.
"""
from __future__ import annotations

import csv
import dataclasses
import hashlib
import importlib
import importlib.util
import io
import json
import re
import sys
import types
import zipfile
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TEMPLATES = REPO / "experiments/baselines/templates"
CXR_ORIGINAL = TEMPLATES / "chexpert_test_preparation/20261006T233406Z/src"
RAD_ORIGINAL = TEMPLATES / "rad_external_evaluation/20261008T151802Z"
VOLUME_SOURCE = REPO / "experiments/runtime/base/remcil/data"
CLASSES = ["Lung Opacity", "Cardiomegaly", "Atelectasis", "Pleural Effusion", "Consolidation"]
CXR_GOLD_SHA256 = "307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0"
RAD_RECORD_ID = "6406114"
RAD_CSVS = ("Summary_3630.csv", "CT_Scan_Metadata_Complete_35747.csv", "Extrema_35747.csv",
            "Indications_35747.csv", "imgtrain_Abnormality_and_Location_Labels.csv",
            "imgvalid_Abnormality_and_Location_Labels.csv", "imgtest_Abnormality_and_Location_Labels.csv")
LUNG_LOCATIONS = ["left_upper", "left_mid", "left_lower", "right_upper", "right_mid", "right_lower", "right_lung", "left_lung", "lung"]
RAD_FIELDS = {name: [abnormality + "*" + location for location in locations]
              for name, abnormality, locations in (
                  ("Lung Opacity", "opacity", LUNG_LOCATIONS), ("Cardiomegaly", "cardiomegaly", ["heart"]),
                  ("Atelectasis", "atelectasis", LUNG_LOCATIONS), ("Pleural Effusion", "pleural_effusion", LUNG_LOCATIONS),
                  ("Consolidation", "consolidation", LUNG_LOCATIONS))}


def digest(path, algorithm="sha256"):
    result = hashlib.new(algorithm)
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            result.update(chunk)
    return result.hexdigest()


def canonical_digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False, default=lambda x: x.item()) + "\n")


def rows(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("Missing or duplicate CSV columns: " + str(path))
        return list(reader), reader.fieldnames


def unique(records, column):
    result = {}
    for row in records:
        key = row[column]
        if not key or key in result:
            raise ValueError("Empty or duplicate " + column)
        result[key] = row
    return result


def safe_path(root, relative):
    name = Path(relative)
    if name.is_absolute() or ".." in name.parts:
        raise ValueError("Expected a relative official file path")
    path = (root / name).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError("Input path escapes the dataset root")
    return path


def load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def original_volume_modules():
    spec = json.loads((RAD_ORIGINAL / "preprocessing.frozen.json").read_text())
    for name, expected in spec["source_hashes"].items():
        if digest(VOLUME_SOURCE / name) != expected:
            raise ValueError("Original RAD preprocessing source differs: " + name)
    # A separate namespace avoids an installed/previously loaded remcil variant.
    namespace = "_medical_cil_external_frozen_volume"
    if namespace not in sys.modules:
        package = types.ModuleType(namespace)
        package.__path__ = [str(VOLUME_SOURCE)]
        sys.modules[namespace] = package
    return importlib.import_module(namespace + ".volume_preprocess"), importlib.import_module(namespace + ".volume_qc")


def parse_cxr_label(value):
    text = str(value).strip().lower() if value is not None else ""
    if text in ("1", "1.0", "true"):
        return 1, 1
    if text in ("0", "0.0", "false"):
        return 0, 1
    return 0, 0


def rad_target(row, fields):
    values = [row[field] for field in fields]
    if any(value not in ("", "0", "0.0", "1", "1.0") for value in values):
        raise ValueError("RAD label outside the official binary/blank domain")
    if any(value in ("1", "1.0") for value in values):
        return 1, 1
    if all(value in ("0", "0.0") for value in values):
        return 0, 1
    return 0, 0


def fresh_output(output):
    output = Path(output).resolve()
    if output.is_relative_to(REPO):
        raise ValueError("Keep external cohorts and pixel caches outside the repository")
    if output.exists():
        raise FileExistsError("Output must be a new directory")
    output.mkdir(parents=True)
    write_json(output / "INCOMPLETE.json", {"status": "PREPARING", "usable_for_inference": False})
    return output


def save_array(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as handle:
        np.save(handle, array, allow_pickle=False)
    return {"path": str(path.resolve()), "sha256": digest(path)}


def provenance(paths):
    return [{"path": str(Path(path).resolve()), "sha256": digest(path)} for path in paths]


def finish(output, source, profile, samples, preprocessing, inputs, audit):
    if not samples or len({row["sample_id"] for row in samples}) != len(samples):
        raise ValueError("Empty or duplicate cohort sample identities")
    cohort = {"schema_version": 1, "protocol_id": "medical_cil_external_" + source + "_v1",
              "cohort_profile": profile, "source": source, "classes": CLASSES, "samples": samples,
              "preprocessing": preprocessing, "inputs": inputs, "audit": audit,
              "sample_order": "lexicographic official study/NoteAcc identity",
              "all_masked_samples_retained": True, "prediction_accessed": False}
    cohort["sample_identity_sha256"] = canonical_digest(samples)
    write_json(output / "cohort.json", cohort)
    (output / "INCOMPLETE.json").unlink()
    return cohort


def check_profile(profile):
    if profile not in ("paper", "synthetic"):
        raise ValueError("cohort_profile must be paper or synthetic")


def prepare_cxr(root, labels, image_labels, output, *, cohort_profile="paper"):
    """CheXpert independent test: all official frontal images, grouped by Study."""
    from PIL import Image
    check_profile(cohort_profile)
    root, labels, image_labels = Path(root).resolve(), Path(labels), Path(image_labels)
    gold_rows, gold_columns = rows(labels)
    image_rows, image_columns = rows(image_labels)
    gold, images = unique(gold_rows, "Study"), unique(image_rows, "Path")
    diseases = [name for name in gold_columns if name != "Study"]
    if set(diseases) != set(image_columns) - {"Path"} or not set(CLASSES).issubset(diseases):
        raise ValueError("Study and image label schemas differ")
    if cohort_profile == "paper":
        if digest(labels) != CXR_GOLD_SHA256:
            raise ValueError("Official CheXpert groundtruth.csv differs from the paper release")
        if len(diseases) != 14 or len(gold) != 500 or len(images) != 668:
            raise ValueError("Paper CheXpert population requires 500 studies, 668 images and 14 labels")
    source_inputs = provenance([labels, image_labels])
    by_study = {key: [] for key in gold}
    views = Counter()
    for image_id, row in sorted(images.items()):
        relative = Path(image_id)
        if len(relative.parts) != 4 or relative.parts[0] != "test":
            raise ValueError("Expected test/patient.../study.../viewN_frontal|lateral.jpg")
        study = "CheXpert-v1.0/" + relative.parent.as_posix()
        if study not in gold:
            raise ValueError("Image Study absent from official ground truth")
        for disease in diseases:
            if parse_cxr_label(row[disease]) != parse_cxr_label(gold[study][disease]):
                raise ValueError("Image/Study label conflict: " + image_id + ": " + disease)
        match = re.fullmatch(r"view[1-9][0-9]*_(frontal|lateral)\.jpg", relative.name)
        if match is None:
            raise ValueError("Unknown publisher filename; cohort cannot be silently reduced")
        view = match.group(1)
        views[view] += 1
        by_study[study].append((image_id, safe_path(root, image_id), view))
    if any(not any(view == "frontal" for _, _, view in group) for group in by_study.values()):
        raise ValueError("A ground-truth Study lacks a usable frontal image; no silent exclusion")
    if cohort_profile == "paper" and (views["frontal"], views["lateral"]) != (518, 150):
        raise ValueError("Paper CheXpert view counts differ from 518 frontal / 150 lateral")
    original = load_source("_medical_cil_external_cxr_original", CXR_ORIGINAL / "original_preprocessing.py")
    spec = {"cache_dtype": "uint8", "cache_shape": [224, 224], "source_interface": "native_2d",
            "geometry": "original decode L; longest side 224 bilinear, centered constant zero padding",
            "normalization": {"cast": "float32", "channel_axis": 0, "scale": 255.0, "mean": 0.5, "std": 0.25},
            "prediction_aggregation": "sigmoid once per frontal image; classwise probability maximum within each Study",
            "view_policy": "official filename frontal; AP/PA unavailable"}
    preprocessing = {"spec": spec, "normalization": spec["normalization"], "interface_sha256": canonical_digest(spec),
                     "source_sha256": {"original_preprocessing.py": digest(CXR_ORIGINAL / "original_preprocessing.py"),
                                       "data.py": digest(Path(__file__))}}
    output = fresh_output(output)
    samples, image_audit = [], []
    for study, group in sorted(by_study.items()):
        cached = []
        for image_id, path, view in group:
            before = path.stat()
            payload = path.read_bytes()
            raw_sha = hashlib.sha256(payload).hexdigest()
            with Image.open(io.BytesIO(payload)) as image:
                if image.format != "JPEG":
                    raise ValueError("CheXpert file is not JPEG")
                image.load()  # Lateral files also undergo the original full-decode check.
            if (before.st_size, before.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
                raise ValueError("CheXpert image changed during reading")
            record = {"image_id": image_id, "raw_path": str(path), "raw_sha256": raw_sha, "view": view, "bytes": len(payload)}
            if view == "frontal":
                array = original.decode_radiograph_uint8(io.BytesIO(payload))
                if array.dtype != np.uint8 or array.shape != (224, 224):
                    raise ValueError("Original CXR transform violated cache shape/type")
                name = hashlib.sha256(image_id.encode()).hexdigest()
                record.update(save_array(output / "cache" / (name + ".npy"), array))
                cached.append(record)
            image_audit.append(record)
        parsed = [parse_cxr_label(gold[study][name]) for name in CLASSES]
        samples.append({"sample_id": study, "patient_id": study.rsplit("/", 1)[0],
                        "target": [value for value, _ in parsed], "mask": [mask for _, mask in parsed], "images": cached})
    if provenance([labels, image_labels]) != source_inputs:
        raise ValueError("CheXpert metadata changed during preparation")
    write_json(output / "image_audit.json", image_audit)
    return finish(output, "cxr", cohort_profile, samples, preprocessing, source_inputs,
                  {"dataset_root": str(root), "studies": len(samples), "patients": len({row["patient_id"] for row in samples}),
                   "images": len(images), "views": dict(views), "decode_failures": 0,
                   "all_masked_samples": sum(not any(row["mask"]) for row in samples),
                   "raw_image_checksums": "local identity; publisher image checksums unavailable",
                   "image_audit_sha256": digest(output / "image_audit.json")})


def official_file(path, item):
    if path.stat().st_size != item["size"]:
        raise ValueError("RAD official file size differs: " + path.name)
    expected = item["checksum"]
    if not re.fullmatch(r"md5:[0-9a-f]{32}", expected) or "md5:" + digest(path, "md5") != expected:
        raise ValueError("RAD official MD5 differs: " + path.name)


def rad_metadata(root, record, profile):
    if profile == "paper" and str(record.get("id")) != RAD_RECORD_ID:
        raise ValueError("Use the pinned Zenodo record 6406114")
    files = unique(record["files"], "key")
    expected = set(files)
    csv_names = {name for name in expected if name.endswith(".csv")}
    volumes = {name for name in expected if name.endswith(".npz")}
    if csv_names != set(RAD_CSVS) or any(Path(name).name != name for name in expected):
        raise ValueError("RAD official file inventory/schema differs")
    if profile == "paper" and len(volumes) != 3630:
        raise ValueError("Paper RAD cohort requires all 3,630 released scans")
    actual = {path.name for path in root.iterdir() if path.is_file() and path.suffix in (".csv", ".npz")}
    if actual != csv_names | volumes:
        raise ValueError("RAD directory has missing or extra CSV/NPZ files")
    tables, inputs, headers = {}, [], {}
    for name in sorted(csv_names):
        path = root / name
        official_file(path, files[name])
        tables[name], headers[name] = rows(path)
        inputs.append({"path": str(path), "sha256": digest(path), "official_checksum": files[name]["checksum"]})
    summary = unique(tables["Summary_3630.csv"], "NoteAcc_DEID")
    metadata = unique(tables["CT_Scan_Metadata_Complete_35747.csv"], "NoteAcc_DEID")
    extrema = unique(tables["Extrema_35747.csv"], "NoteAcc_DEID")
    indications = unique(tables["Indications_35747.csv"], "NoteAcc_DEID")
    if len(summary) != len(volumes) or (profile == "paper" and len(summary) != 3630):
        raise ValueError("RAD summary/volume population mismatch")
    label_rows, label_headers = {}, []
    for split in ("imgtrain", "imgvalid", "imgtest"):
        name = split + "_Abnormality_and_Location_Labels.csv"
        label_headers.append(headers[name])
        for row in tables[name]:
            key = row["NoteAcc_DEID"]
            if key in label_rows:
                raise ValueError("Duplicate RAD label NoteAcc across splits")
            if any(value not in ("", "0", "0.0", "1", "1.0") for column, value in row.items() if column != "NoteAcc_DEID"):
                raise ValueError("RAD label value domain differs")
            label_rows[key] = (split, row)
    if label_headers[0] != label_headers[1] or label_headers[0] != label_headers[2] or set(label_rows) != set(summary):
        raise ValueError("RAD label schemas or cohort identities differ")
    split_map = {"imgtrain": "imgtrain", "imgvalid_a": "imgvalid", "imgtest_a": "imgtest",
                 "imgtest_b": "imgtest", "imgtest_c": "imgtest", "imgtest_d": "imgtest"}
    cohort = []
    for key, summary_row in sorted(summary.items()):
        meta, extreme, indication = metadata[key], extrema[key], indications[key]
        split, labels = label_rows[key]
        if not summary_row["MRN_DEID"] or len({row["MRN_DEID"] for row in (summary_row, meta, extreme, indication)}) != 1:
            raise ValueError("RAD patient crosswalk conflict")
        for column in ("Subset_Assigned", "Set_Assigned"):
            if len({row[column] for row in (summary_row, meta, extreme)}) != 1:
                raise ValueError("RAD split identity conflict")
        if split_map[summary_row["Subset_Assigned"]] != split:
            raise ValueError("RAD assigned subset differs from label file")
        name = meta["VolumeAcc_DEID"]
        if name != extreme["VolumeAcc_DEID"] or name not in volumes:
            raise ValueError("RAD NoteAcc/VolumeAcc crosswalk conflict")
        parsed = [rad_target(labels, RAD_FIELDS[disease]) for disease in CLASSES]
        cohort.append({"sample_id": key, "patient_id": summary_row["MRN_DEID"], "file": name,
                       "metadata": meta, "extrema": extreme, "official": files[name], "official_split": split,
                       "target": [value for value, _ in parsed], "mask": [mask for _, mask in parsed]})
    if {row["file"] for row in cohort} != volumes or len({row["file"] for row in cohort}) != len(cohort):
        raise ValueError("RAD volumes are not a one-to-one cover of the released cohort")
    return cohort, inputs


def convert_rad(path, row, volume_module, qc_module):
    before = path.stat()
    official_file(path, row["official"])
    raw_sha = digest(path)
    with zipfile.ZipFile(path) as archive:
        members = archive.infolist()
        if [member.filename for member in members] != ["ct.npy"] or members[0].flag_bits & 1:
            raise ValueError("RAD NPZ must contain only unencrypted ct.npy")
        with archive.open(members[0]) as handle:
            array = np.lib.format.read_array(handle, allow_pickle=False)
            if handle.read():
                raise ValueError("Trailing bytes in RAD ct.npy")
    if (before.st_size, before.st_mtime_ns) != (path.stat().st_size, path.stat().st_mtime_ns):
        raise ValueError("RAD volume changed during reading")
    meta, extreme = row["metadata"], row["extrema"]
    shape = [int(float(meta["final_numslices"])), int(float(meta["final_square"])), int(float(meta["final_square"]))]
    if array.dtype != np.int16 or array.ndim != 3 or list(array.shape) != shape or shape != [int(float(extreme["shape" + str(i)])) for i in range(3)]:
        raise ValueError("RAD dtype or official geometry mismatch")
    if meta["orig_orientation"] != "1,0,0,0,1,0" or float(meta["final_spacing"]) != .8:
        raise ValueError("Unsupported RAD orientation/spacing; do not invent an affine")
    if array.min() < -1000 or array.max() > 1000:
        raise ValueError("RAD upstream HU clipping contract differs")
    canonical = volume_module.Canonical(array=array[::-1, ::-1, ::-1], spacing=(.8,) * 3, original_orientation="IPL_release_convention")
    orientation = volume_module.check_orientation(canonical.array)
    peak = qc_module.air_peak(canonical.array, slice_axis=0)
    if orientation.verdict == "undefined" or peak.verdict == "undefined":
        raise ValueError("Undefined RAD QC instrument; no silent cohort reduction")
    result, measurement = volume_module.prepare(canonical, volume_module.InputConfig(name="body_iso", crop_to_body=True))
    if measurement["body_box"]["fill"] <= 0 or result.dtype != np.int16 or result.shape != (112, 112, 112):
        raise ValueError("Empty body or original RAD transform contract differs")
    bounds = [(extreme["sup_axis0min"], extreme["inf_axis0max"]), (extreme["ant_axis1min"], extreme["pos_axis1max"]),
              (extreme["rig_axis2min"], extreme["lef_axis2max"])]
    audit = {"raw_sha256": raw_sha, "official_checksum": row["official"]["checksum"],
             "crc32": f"{members[0].CRC:08x}", "source_shape": shape, "source_range": [int(array.min()), int(array.max())],
             "extrema_bounds_valid": all(0 <= float(low) <= float(high) <= shape[i] for i, (low, high) in enumerate(bounds)),
             "orientation": {**dataclasses.asdict(orientation), "verdict": orientation.verdict},
             "air_peak": {**dataclasses.asdict(peak), "verdict": peak.verdict}, "measurements": measurement}
    return result, audit


def prepare_ct(root, record_path, output, *, cohort_profile="paper"):
    check_profile(cohort_profile)
    root, record_path = Path(root).resolve(), Path(record_path)
    record = json.loads(record_path.read_text())
    cohort, inputs = rad_metadata(root, record, cohort_profile)
    inputs += provenance([record_path])
    volume, qc = original_volume_modules()
    spec = {"cache_dtype": "int16", "cache_shape": [112, 112, 112], "source_interface": "native_3d",
            "normalization": {"cast": "float32", "channel_axis": 0, "scale": 1.0, "mean": 0.0, "std": 1.0},
            "upstream": "RAD release HU clipped [-1000,1000] and resampled to 0.8mm; no additional HU rescale",
            "orientation": "stored IPL reversed on axes 0,1,2 to SAR; no invented affine",
            "geometry": "original body_iso, crop_to_body=True, isotropic_mm=None, HU floor -1024, shape112^3",
            "prediction_aggregation": "one scan, one image; sigmoid once",
            "qc": "original advisory flags retained; undefined instrument/empty body/schema or checksum errors stop preparation"}
    sources = {name: digest(VOLUME_SOURCE / name) for name in ("volume_preprocess.py", "volume_qc.py", "qc_instrument.py")}
    sources["data.py"] = digest(Path(__file__))
    preprocessing = {"spec": spec, "normalization": spec["normalization"], "interface_sha256": canonical_digest(spec), "source_sha256": sources}
    output = fresh_output(output)
    samples = []
    for row in cohort:
        array, audit = convert_rad(root / row["file"], row, volume, qc)
        key = hashlib.sha256(row["sample_id"].encode()).hexdigest()
        image = save_array(output / "cache" / (key + ".npy"), array)
        image.update(raw_path=str(root / row["file"]), raw_sha256=audit["raw_sha256"], official_checksum=row["official"]["checksum"])
        write_json(output / "qc" / (key + ".json"), audit)
        samples.append({"sample_id": row["sample_id"], "patient_id": row["patient_id"], "target": row["target"],
                        "mask": row["mask"], "images": [image], "official_split": row["official_split"],
                        "qc": {"path": str(output / "qc" / (key + ".json")), "sha256": digest(output / "qc" / (key + ".json"))}})
    for item in inputs:
        if digest(item["path"]) != item["sha256"]:
            raise ValueError("RAD metadata changed during preparation")
    return finish(output, "ct", cohort_profile, samples, preprocessing, inputs,
                  {"dataset_root": str(root), "release_record_id": str(record.get("id")), "scans": len(samples), "patients": len({row["patient_id"] for row in samples}),
                   "official_splits": dict(Counter(row["official_split"] for row in samples)),
                   "all_masked_samples": sum(not any(row["mask"]) for row in samples),
                   "label_mapping": RAD_FIELDS, "reference_standard": "SARLE report extraction; not expert volumetric annotation",
                   "cohort_scope": "all released scans across official splits; no new split or outcome-based exclusions"})
