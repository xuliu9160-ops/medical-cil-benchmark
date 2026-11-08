"""Synthetic image checks against a materialized original preprocessing runtime."""
import hashlib
import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.environ.get("MEDICAL_CIL_RUNTIME"), "Set MEDICAL_CIL_RUNTIME to materialized MD-MCIL/code/four-stage")
class PixelPreparation(unittest.TestCase):
    def test_shapes_padding_cache_reuse_and_tamper_rejection(self):
        import numpy as np
        import nibabel as nib
        from PIL import Image
        spec = importlib.util.spec_from_file_location("pixel_preparation", REPO / "scripts/prepare_data.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        runtime = Path(os.environ["MEDICAL_CIL_RUNTIME"])
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            mimic, ct = root / "mimic", root / "ct"
            mimic.mkdir()
            ct.mkdir()
            Image.fromarray(np.tile(np.arange(60, dtype=np.uint8) * 4, (120, 1))).save(mimic / "synthetic.jpg")
            digest = hashlib.sha256((mimic / "synthetic.jpg").read_bytes()).hexdigest()
            (mimic / "SHA256SUMS.txt").write_text(digest + "  synthetic.jpg\n")
            raw = np.full((64, 64, 64), -1000, dtype=np.float32)
            raw[12:52, 10:54, 8:56] = 50
            raw[25:30, 25:30, 25:30] = 1000
            nib.save(nib.Nifti1Image(raw, np.diag([5., 5., 5., 1.])), ct / "synthetic.nii.gz")
            row2 = dict(source_dataset="mimic_cxr_jpg", raw_path="synthetic.jpg")
            row3 = dict(source_dataset="ct_rate", raw_path="synthetic.nii.gz")
            cache = module.PixelCache(runtime, root / "cache", mimic, ct)
            result2, result3 = cache.bind("a" * 64, row2), cache.bind("b" * 64, row3)
            image, volume = np.load(result2["processed_path"]), np.load(result3["processed_path"])
            self.assertEqual(image.shape, (224, 224))
            self.assertEqual(image.dtype, np.uint8)
            self.assertTrue((image[:, :56] == 0).all() and (image[:, 168:] == 0).all())
            self.assertGreater(image[:, 56:168].std(), 0)
            self.assertEqual(volume.shape, (112, 112, 112))
            self.assertEqual(volume.dtype, np.int16)
            self.assertGreaterEqual(volume.min(), -1024)
            cache.assert_pipeline_unchanged()
            fresh = module.PixelCache(runtime, root / "cache", mimic, ct)
            self.assertEqual(fresh.bind("a" * 64, row2), result2)
            self.assertEqual(fresh.bind("b" * 64, row3), result3)
            Path(result2["processed_path"]).write_bytes(b"changed")
            altered = module.PixelCache(runtime, root / "cache", mimic, ct)
            with self.assertRaises(ValueError):
                altered.bind("a" * 64, row2)


if __name__ == "__main__":
    unittest.main()
