"""Scientific invariants for local reconstruction; all records are synthetic."""
import copy
import csv
import gzip
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


FROZEN = load("test_frozen", REPO / "experiments/baselines/tools/rebuild_split.py")
PREPARE = load("test_prepare", REPO / "scripts/prepare_data.py")
FIELDS = ["source_dataset", "patient_id", "study_id", "dicom_id", "scan_id", "reconstruction_id", "raw_path"]


def fixture():
    profiles = [dict(source_valid_label_mask="11", exclusion_reason="", stage_id="T0", qc_status="ok",
                     label_source="chexpert_labeler_silver"),
                dict(source_valid_label_mask="10", exclusion_reason="file_absent", stage_id="T0", qc_status="file_absent",
                     label_source="chexpert_labeler_silver")]
    rows = []
    for index in range(2):
        row = dict(source_dataset="mimic_cxr_jpg", patient_id=str(100 + index), study_id=str(200 + index),
                   dicom_id=f"image{index}", scan_id="", reconstruction_id="",
                   raw_path=f"files/p10/p{100 + index}/s{200 + index}/image{index}.jpg",
                   global_target_vector="10" if index == 0 else "00",
                   processed_path=f"/private/synthetic/cache{index}.npy", processed_checksum="e" * 64)
        row.update(profiles[index])
        rows.append(row)
    header = dict(format=1, key_fields=FIELDS, columns=list(rows[0]), target_class_names=["Cardiomegaly", "Pleural Effusion"],
                  source_file_sha256="f" * 64, ordered_labels_digest=FROZEN.labels_digest(rows))
    members = [[FROZEN.member_key(row, FIELDS), index] for index, row in enumerate(rows)]
    return header, members, profiles, rows


def write_recipe(root, header, members, profiles):
    path = root / "benchmark_v0.2.0/mimic_t0_train.jsonl.gz"
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt") as handle:
        for value in [header, *members]:
            handle.write(json.dumps(value) + "\n")
    path.with_name("mimic_t0_train.profiles.json").write_text(json.dumps(profiles))
    return path


class FrozenSemantics(unittest.TestCase):
    def test_frozen_replay_accepts_different_local_cache_path(self):
        header, members, profiles, rows = fixture()
        rows[0]["processed_path"] = "/another/machine/local.npy"
        self.assertEqual(FROZEN.validate_rows(rows, header, members, profiles, require_cache=True)["included"], 1)

    def test_changed_identity_order_targets_masks_exclusions_and_cache_are_rejected(self):
        header, members, profiles, rows = fixture()
        mutations = [lambda x: x.reverse(), lambda x: x[0].update(patient_id="different"),
                     lambda x: x[0].update(global_target_vector="01"),
                     lambda x: x[0].update(source_valid_label_mask="10"),
                     lambda x: x[1].update(exclusion_reason=""),
                     lambda x: x[0].update(processed_checksum=""),
                     lambda x: x[0].update(stage_id="T1")]
        for mutate in mutations:
            changed = copy.deepcopy(rows)
            mutate(changed)
            with self.assertRaises(ValueError):
                FROZEN.validate_rows(changed, header, members, profiles, require_cache=True)

    def test_excluded_missing_image_needs_no_cache(self):
        header, members, profiles, rows = fixture()
        rows[1]["processed_path"] = rows[1]["processed_checksum"] = ""
        FROZEN.validate_rows(rows, header, members, profiles, require_cache=True)

    def test_target_uncertainty_and_expert_rename(self):
        self.assertEqual(PREPARE.targets({"Cardiomegaly": "-1", "Airspace Opacity": "1"},
                                        ["Cardiomegaly", "Lung Opacity", "Pleural Effusion"]), ("010", "010"))
        with self.assertRaises(ValueError):
            PREPARE.targets({"Cardiomegaly": "2"}, ["Cardiomegaly"])

    def test_official_metadata_route_preserves_labels_and_frozen_exclusion(self):
        header, members, profiles, expected = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            def write(name, records, columns=None):
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                opener = gzip.open if path.suffix == ".gz" else open
                with opener(path, "wt", newline="") as handle:
                    writer = csv.DictWriter(handle, fieldnames=columns or list(records[0]))
                    writer.writeheader()
                    writer.writerows(records)
            write("mimic-cxr-2.0.0-metadata.csv.gz", [dict(subject_id=str(100 + i), study_id=str(200 + i), dicom_id=f"image{i}") for i in range(2)])
            write("mimic-cxr-2.0.0-chexpert.csv.gz", [dict(study_id="200", Cardiomegaly="1", **{"Pleural Effusion": "0"}),
                                                        dict(study_id="201", Cardiomegaly="0", **{"Pleural Effusion": "-1"})])
            write("mimic-cxr-2.1.0-test-set-labeled.csv", [dict(study_id="200", Cardiomegaly="0", **{"Pleural Effusion": "1"})])
            for split in ("train", "valid"):
                write(f"multi_abnormality_labels/{split}_predicted_labels.csv", [], ["VolumeName", "Cardiomegaly"])
            candidates = PREPARE.read_official_candidates(root, root, {key for key, _ in members}, FIELDS)
            rows = PREPARE.reconstruct_rows(header, members, profiles, candidates)
            self.assertEqual([row["global_target_vector"] for row in rows], ["10", "00"])
            self.assertEqual(rows[1]["exclusion_reason"], "file_absent")
            self.assertEqual(rows[0]["processed_path"], "")
            with self.assertRaises(ValueError):
                FROZEN.validate_rows(rows, header, members, profiles, require_cache=True)
            # An expert-only label disagreement is retained, not replaced by silver.
            expert_profiles = copy.deepcopy(profiles)
            expert_profiles[0]["label_source"] = "radiologist_expert_gold"
            expert_header = dict(header)
            expert_rows = copy.deepcopy(expected)
            expert_rows[0]["global_target_vector"] = "01"
            expert_header["ordered_labels_digest"] = FROZEN.labels_digest(expert_rows)
            actual = PREPARE.reconstruct_rows(expert_header, members, expert_profiles, candidates)
            self.assertEqual(actual[0]["global_target_vector"], "01")


class ParquetIntegration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import pyarrow
            import pandas
        except ImportError as error:
            raise unittest.SkipTest("Install PyArrow and pandas for Parquet integration checks") from error

    def test_reconstructed_mode_accepts_verified_bytes_and_binds_derived_protocol(self):
        import pyarrow as pa
        import pyarrow.parquet as pq
        header, members, profiles, rows = fixture()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            recipes = root / "experiments/baselines/splits"
            recipe = write_recipe(recipes, header, members, profiles)
            tools = recipes.parent / "tools"
            tools.mkdir()
            (tools / "rebuild_split.py").write_bytes((REPO / "experiments/baselines/tools/rebuild_split.py").read_bytes())
            inputs = root / "inputs"
            source = inputs / "benchmark_v0.2.0/manifests/mimic_t0_train.parquet"
            source.parent.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(rows), source)
            self.assertNotEqual(FROZEN.sha256(source), header["source_file_sha256"])
            FROZEN.verify_manifest(source, recipe, expected_original_sha=header["source_file_sha256"])
            package = root / "experiments/adaptation_and_robustness"
            (package / "tools").mkdir(parents=True)
            (package / "splits").mkdir()
            tool = package / "tools/rebuild_splits.py"
            tool.write_bytes((REPO / "experiments/adaptation_and_robustness/tools/rebuild_splits.py").read_bytes())
            output = "new_methods/protocols/ordinary4/manifests/mimic_t0_train.parquet"
            transformation = dict(input=str(source.relative_to(inputs)), output=output, input_sha256=header["source_file_sha256"],
                                  original_output_sha256="d" * 64, rows=2, target_permutation=[1, 0],
                                  overrides={"stage_id": {"constant": "T1"}})
            with gzip.open(package / "splits/frozen_recipes.json.gz", "wt") as handle:
                json.dump([transformation], handle)
            work = root / "work"
            protocol = work / "new_methods/protocols/ordinary4/protocol.json"
            protocol.parent.mkdir(parents=True)
            protocol.write_text(json.dumps({"data_binding": {"manifest_sha256": {"mimic_t0_train": "d" * 64}}}))
            command = [sys.executable, str(tool), "--inputs", str(inputs), "--work", str(work)]
            strict = subprocess.run(command, capture_output=True, text=True)
            self.assertNotEqual(strict.returncode, 0)
            self.assertFalse((work / output).exists())
            rebuilt = subprocess.run(command + ["--input-mode", "reconstructed"], capture_output=True, text=True)
            self.assertEqual(rebuilt.returncode, 0, rebuilt.stderr)
            actual = pq.read_table(work / output).to_pylist()
            self.assertEqual(actual[0]["global_target_vector"], "01")
            self.assertEqual(actual[0]["stage_id"], "T1")
            self.assertEqual(json.loads(protocol.read_text())["data_binding"]["manifest_sha256"]["mimic_t0_train"], FROZEN.sha256(work / output))
            report = json.loads((work / "split_rebuild.json").read_text())
            self.assertEqual(report["input_mode"], "reconstructed")
            rows[0]["global_target_vector"] = "00"
            pq.write_table(pa.Table.from_pylist(rows), source)
            bad = subprocess.run([sys.executable, str(tool), "--inputs", str(inputs), "--work", str(root / "bad"),
                                  "--input-mode", "reconstructed"], capture_output=True, text=True)
            self.assertNotEqual(bad.returncode, 0)
            self.assertFalse((root / "bad" / output).exists())


if __name__ == "__main__":
    unittest.main()
