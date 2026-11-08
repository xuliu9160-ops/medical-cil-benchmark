"""External cohort reconstruction on invented records and images only."""
import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("external_data_tested", REPO / "experiments/external_evaluation/data.py")
DATA = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DATA)


def write_csv(path, rows, columns=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns or list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def cxr_fixture(root):
    ground, image_rows = [], []
    for patient, unknown in (("patient1", False), ("patient2", True)):
        study = f"CheXpert-v1.0/test/{patient}/study1"
        labels = {name: "" if unknown else ("1" if name == "Cardiomegaly" else "0") for name in DATA.CLASSES}
        ground.append(dict(Study=study, **labels))
        views = ["view1_frontal.jpg", "view2_frontal.jpg", "view3_lateral.jpg"] if patient == "patient1" else ["view1_frontal.jpg"]
        for view in views:
            relative = f"test/{patient}/study1/{view}"
            path = root / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(np.tile(np.arange(40, dtype=np.uint8) * 6, (80, 1))).save(path)
            image_rows.append(dict(Path=relative, **labels))
    write_csv(root / "groundtruth.csv", ground)
    write_csv(root / "test_labels.csv", image_rows)
    return root / "groundtruth.csv", root / "test_labels.csv"


def rad_fixture(root):
    root.mkdir(parents=True)
    summary, metadata, extrema, indications = [], [], [], []
    label_columns = ["NoteAcc_DEID", *[field for name in DATA.CLASSES for field in DATA.RAD_FIELDS[name]]]
    labels = []
    for index in range(2):
        key, volume = f"note{index}", f"volume{index}.npz"
        identity = dict(NoteAcc_DEID=key, MRN_DEID="patient1", Subset_Assigned="imgtrain", Set_Assigned="train")
        summary.append(identity)
        metadata.append(dict(identity, VolumeAcc_DEID=volume, final_numslices="64", final_square="64",
                             final_spacing="0.8", orig_orientation="1,0,0,0,1,0"))
        extrema.append(dict(identity, VolumeAcc_DEID=volume, shape0="64", shape1="64", shape2="64",
                            sup_axis0min="0", inf_axis0max="64", ant_axis1min="0", pos_axis1max="64", rig_axis2min="0", lef_axis2max="64"))
        indications.append(dict(NoteAcc_DEID=key, MRN_DEID="patient1"))
        row = {column: "" if index == 1 else "0.0" for column in label_columns}
        row["NoteAcc_DEID"] = key
        if index == 0:
            row["cardiomegaly*heart"] = "1.0"
            row["opacity*left_upper"] = "1"
            row["opacity*right_lower"] = ""  # explicit positive wins over another unknown location
        labels.append(row)
        array = np.full((64, 64, 64), -1000, dtype=np.int16)
        array[8:56, 8:56, 8:56] = 50
        array[10:54, 40:50, 24:32] = 900
        np.savez_compressed(root / volume, ct=array)
    for name, table in zip(DATA.RAD_CSVS[:4], (summary, metadata, extrema, indications)):
        write_csv(root / name, table)
    write_csv(root / DATA.RAD_CSVS[4], labels, label_columns)
    write_csv(root / DATA.RAD_CSVS[5], [], label_columns)
    write_csv(root / DATA.RAD_CSVS[6], [], label_columns)
    record = {"id": "synthetic", "files": [{"key": path.name, "size": path.stat().st_size,
                                           "checksum": "md5:" + DATA.digest(path, "md5")} for path in sorted(root.iterdir())]}
    return record


class ExternalData(unittest.TestCase):
    def test_chexpert_study_images_and_all_masked_patients_are_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels, image_labels = cxr_fixture(root / "raw")
            cohort = DATA.prepare_cxr(root / "raw", labels, image_labels, root / "out", cohort_profile="synthetic")
            self.assertEqual(cohort["source"], "cxr")
            self.assertEqual([len(row["images"]) for row in cohort["samples"]], [2, 1])
            self.assertEqual(cohort["audit"]["views"], {"frontal": 3, "lateral": 1})
            self.assertEqual(cohort["samples"][1]["mask"], [0] * 5)
            self.assertEqual(cohort["audit"]["patients"], 2)
            self.assertEqual(cohort["preprocessing"]["interface_sha256"], DATA.canonical_digest(cohort["preprocessing"]["spec"]))
            array = np.load(cohort["samples"][0]["images"][0]["path"])
            self.assertEqual(array.dtype, np.uint8)
            self.assertEqual(array.shape, (224, 224))
            self.assertTrue((array[:, :56] == 0).all())
            self.assertFalse((root / "out/INCOMPLETE.json").exists())
            self.assertTrue((root / "out/cohort.json").is_file())
            with self.assertRaises(ValueError):
                DATA.prepare_cxr(root / "raw", labels, image_labels, root / "paper", cohort_profile="paper")

    def test_chexpert_label_conflicts_fail_before_cache_creation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            labels, image_labels = cxr_fixture(root / "raw")
            image_rows, columns = DATA.rows(image_labels)
            image_rows[0]["Cardiomegaly"] = "0"
            write_csv(image_labels, image_rows, columns)
            with self.assertRaisesRegex(ValueError, "conflict"):
                DATA.prepare_cxr(root / "raw", labels, image_labels, root / "out", cohort_profile="synthetic")
            self.assertFalse((root / "out").exists())

    def test_chexpert_uncertainty_and_filename_path_guards(self):
        self.assertEqual(DATA.parse_cxr_label("-1"), (0, 0))
        self.assertEqual(DATA.parse_cxr_label("False"), (0, 1))
        self.assertEqual(DATA.parse_cxr_label("true"), (1, 1))
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                DATA.safe_path(Path(tmp), "../outside.jpg")

    def test_rad_original_geometry_and_all_masked_scan_retention(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = rad_fixture(root / "raw")
            record_path = root / "record.json"
            DATA.write_json(record_path, record)
            cohort = DATA.prepare_ct(root / "raw", record_path, root / "out", cohort_profile="synthetic")
            self.assertEqual(cohort["classes"], DATA.CLASSES)
            self.assertEqual(cohort["audit"]["patients"], 1)
            self.assertEqual(len(cohort["samples"]), 2)
            self.assertEqual(cohort["samples"][0]["target"][:2], [1, 1])
            self.assertEqual(cohort["samples"][1]["mask"], [0] * 5)
            self.assertEqual(cohort["preprocessing"]["normalization"]["scale"], 1.0)
            volume = np.load(cohort["samples"][0]["images"][0]["path"])
            self.assertEqual(volume.shape, (112, 112, 112))
            self.assertEqual(volume.dtype, np.int16)
            # The asymmetric high-HU stripe starts posterior in stored IPL and
            # moves to low canonical anterior-axis coordinates after reversal.
            bone = np.argwhere(volume > 300)
            self.assertGreater(len(bone), 0)
            self.assertLess(float(bone[:, 1].mean()), 56)
            audit = json.loads(Path(cohort["samples"][0]["qc"]["path"]).read_text())
            self.assertEqual(audit["measurements"]["original_orientation"], "IPL_release_convention")
            self.assertIn("implausible", audit["measurements"]["body_box_verdict"])
            self.assertTrue((root / "out/cohort.json").exists())  # advisory flag never drops the scan
            with self.assertRaises(ValueError):
                DATA.prepare_ct(root / "raw", record_path, root / "paper", cohort_profile="paper")

    def test_rad_rejects_identity_conflict_and_modified_official_volume(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = rad_fixture(root / "raw")
            cohort, _ = DATA.rad_metadata(root / "raw", record, "synthetic")
            volume, qc = DATA.original_volume_modules()
            path = root / "raw" / cohort[0]["file"]
            data = bytearray(path.read_bytes())
            data[-1] ^= 1
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "MD5"):
                DATA.convert_rad(path, cohort[0], volume, qc)
            # Metadata checks must reject patient disagreement, even when the
            # provided official file fingerprint follows the modified fixture.
            meta_path = root / "raw/CT_Scan_Metadata_Complete_35747.csv"
            table, columns = DATA.rows(meta_path)
            table[0]["MRN_DEID"] = "wrong_patient"
            write_csv(meta_path, table, columns)
            item = next(item for item in record["files"] if item["key"] == meta_path.name)
            item.update(size=meta_path.stat().st_size, checksum="md5:" + DATA.digest(meta_path, "md5"))
            with self.assertRaisesRegex(ValueError, "patient crosswalk"):
                DATA.rad_metadata(root / "raw", record, "synthetic")

    def test_rad_location_mapping_never_turns_unknown_into_negative(self):
        fields = DATA.RAD_FIELDS["Pleural Effusion"]
        values = dict.fromkeys(fields, "0")
        self.assertEqual(DATA.rad_target(values, fields), (0, 1))
        values[fields[0]] = ""
        self.assertEqual(DATA.rad_target(values, fields), (0, 0))
        values[fields[1]] = "1"
        self.assertEqual(DATA.rad_target(values, fields), (1, 1))
        values[fields[2]] = "-1"
        with self.assertRaises(ValueError):
            DATA.rad_target(values, fields)


if __name__ == "__main__":
    unittest.main()
