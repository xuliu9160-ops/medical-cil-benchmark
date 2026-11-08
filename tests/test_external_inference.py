"""Real tiny canonical checkpoints; synthetic pixels only, no training."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/external_evaluation"))
from inference import CLASSES, canonical_hash, digest, infer, load_cohort, runtime_fingerprint, runtime_modules

try:
    import numpy as np
    import torch
except ImportError:
    np = torch = None


@unittest.skipIf(torch is None, "PyTorch and NumPy required for actual checkpoint inference")
class ExternalInferenceTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)
        self.code = ROOT / "experiments/runtime/base"
        self.spec_data = dict(schema_version=2, protocol_id="synthetic", protocol_version="1", supervision_policy="introduced_only",
                              sources=[dict(name=name, tensor_rank=rank, dataset="synthetic") for name, rank in (("native_2d", 4), ("native_3d", 5))],
                              global_classes=CLASSES,
                              stages=[dict(name="T0", introduced_classes=CLASSES[:3], supervised_classes_by_source={name: CLASSES[:3] for name in ("native_2d", "native_3d")}),
                                      dict(name="T1", introduced_classes=CLASSES[3:], supervised_classes_by_source={name: CLASSES[3:] for name in ("native_2d", "native_3d")})],
                              source_sampling=dict(anchor_source="native_2d", companion_policy="deterministic_cycle", loss_weights=dict(native_2d=.5, native_3d=.5)),
                              data_binding=dict(preprocessing_version="synthetic", label_version="synthetic", manifest_sha256={}))
        self.protocol_path = self.path / "protocol.json"
        self.protocol_path.write_text(json.dumps(self.spec_data))
        with runtime_modules(self.code) as (checkpoint, protocol):
            from remcil.models.config import ModelConfig, EncoderConfig, Tokenizer2DConfig, Tokenizer3DConfig
            from remcil.models.model import REMCILModel
            config = ModelConfig(EncoderConfig(embed_dim=4, depth=1, num_heads=1, mlp_ratio=2),
                                 Tokenizer2DConfig(image_size=224, patch_size=32, in_channels=1, embed_dim=4),
                                 Tokenizer3DConfig(volume_size=112, patch_size=16, in_channels=1, embed_dim=4), head_init_seed=7)
            torch.manual_seed(7)
            model = REMCILModel(config, 3)
            spec = protocol.ProtocolSpec.from_dict(self.spec_data)
            stages = []
            for name, width in (("T0", 3), ("T1", 5)):
                if model.head.num_classes != width:
                    model.expand_head(width)
                path = self.path / (name+".pt")
                payload = checkpoint.save_canonical_checkpoint(path, model=model, spec=spec, current_stage=name, model_init_seed=7, head_init_seed=7)
                stages.append(dict(stage=name, checkpoint=str(path), checkpoint_sha256=digest(path), model_state_sha256=payload["model_state_sha256"]))
        self.catalog = dict(schema_version=1, runs=[dict(run_id="selected", seed=7, loader="remcil_canonical",
                                                      runtime=dict(code_path=str(self.code), code_sha256=runtime_fingerprint(self.code)),
                                                      protocol=dict(path=str(self.protocol_path), sha256=digest(self.protocol_path)),
                                                      anchors=dict(Cardiomegaly="T0", **{"Pleural Effusion": "T1"}), stages=stages)])
        self.catalog_path = self.path / "catalog.json"
        self.catalog_path.write_text(json.dumps(self.catalog))
        self.cohorts = {}
        for source in ("cxr", "ct"):
            normalization = dict(cast="float32", channel_axis=0, scale=255. if source == "cxr" else 1., mean=.5 if source == "cxr" else 0., std=.25 if source == "cxr" else 1.)
            shape = [224, 224] if source == "cxr" else [112, 112, 112]
            dtype = "uint8" if source == "cxr" else "int16"
            spec = dict(normalization=normalization, cache_shape=shape, cache_dtype=dtype)
            samples = []
            for row in range(2):
                images = []
                for image in range(2 if source == "cxr" else 1):
                    cache = self.path / f"{source}_{row}_{image}.npy"
                    np.save(cache, np.full(shape, 40+row*10+image*20, dtype=dtype), allow_pickle=False)
                    images.append(dict(path=str(cache), sha256=digest(cache)))
                samples.append(dict(sample_id=f"s{row}", patient_id=f"p{row}", target=[row]*5, mask=[1]*5, images=images))
            cohort = dict(schema_version=1, cohort_profile="synthetic", source=source, protocol_id="synthetic", classes=CLASSES, samples=samples, sample_identity_sha256=canonical_hash(samples), all_masked_samples_retained=True,
                          preprocessing=dict(spec=spec, interface_sha256=canonical_hash(spec), normalization=normalization))
            path = self.path / (source+".json")
            path.write_text(json.dumps(cohort))
            self.cohorts[source] = path

    def tearDown(self):
        self.temp.cleanup()

    def test_actual_canonical_model_to_study_scan_and_paired_analysis(self):
        from export import export
        indices = []
        outputs = {}
        for source in ("cxr", "ct"):
            output = self.path / source
            outputs[source] = infer(self.catalog_path, self.cohorts[source], output, batch_size=2, profile="synthetic")
            indices.append(output / "index.json")
            first = outputs[source]["runs"]["selected"]["stages"][0]
            with np.load(output / first["path"], allow_pickle=False) as z:
                self.assertEqual(z["seen_mask"].tolist(), [True, True, True, False, False])
                self.assertTrue(np.isnan(z["probabilities"][:, 3:]).all())
                np.testing.assert_allclose(z["image_probabilities"][:, :3], torch.tensor(z["image_logits"][:, :3]).sigmoid().numpy())
                for row in range(2):
                    expected = z["image_probabilities"][z["image_sample_indices"] == row, :3].max(axis=0)
                    np.testing.assert_array_equal(z["probabilities"][row, :3], expected)
        selection = dict(schema_version=1, partition="internal_development", catalog_sha256=digest(self.catalog_path),
                         pairs=[dict(pool="synthetic", seed=7, A="selected", C="selected")])
        self.selection_path = self.path / "selection.json"
        self.selection_path.write_text(json.dumps(selection))
        thresholds = dict(partition="internal_development", external_labels_used=False, sources={},
                          run_metadata={"selected": dict(seed=7, protocol_sha256=digest(self.protocol_path), catalog_stage_hashes={s["stage"]: s["checkpoint_sha256"] for s in self.catalog["runs"][0]["stages"]})})
        for source in ("cxr", "ct"):
            thresholds["sources"][source] = {"selected": dict(seed=7, anchors=self.catalog["runs"][0]["anchors"], criteria={"sensitivity90": dict(first_thresholds=dict(Cardiomegaly=.5, **{"Pleural Effusion": .5}), final_thresholds=dict(Cardiomegaly=.3, **{"Pleural Effusion": .3}))})}
        threshold_path = self.path / "thresholds.json"
        threshold_path.write_text(json.dumps(thresholds))
        config = export(indices, self.selection_path, threshold_path, self.path/"export", profile="synthetic")
        self.assertEqual(set(config["sources"]), {"cxr", "ct"})
        self.assertEqual(config["sources"]["cxr"]["runs"]["r000_U"]["first_thresholds"]["Cardiomegaly"], .5)
        self.assertEqual(config["sources"]["cxr"]["runs"]["r000_U"]["final_thresholds"]["Cardiomegaly"], .3)
        sys.path.insert(0, str(ROOT / "experiments/retention_analysis"))
        from analyze import analyze
        analyze(config, self.path/"export", self.path/"analysis", 100)
        self.assertTrue((self.path/"analysis/policy_metrics.csv").is_file())
        thresholds["run_metadata"]["selected"]["catalog_stage_hashes"]["T1"] = "0"*64
        threshold_path.write_text(json.dumps(thresholds))
        with self.assertRaisesRegex(ValueError, "different checkpoint trajectory"):
            export(indices, self.selection_path, threshold_path, self.path/"rejected", profile="synthetic")

    def test_synthetic_profile_and_bad_runtime_and_stage_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "profile mismatch"):
            load_cohort(self.cohorts["cxr"])
        altered = copy.deepcopy(self.catalog)
        altered["runs"][0]["runtime"]["code_sha256"] = "0"*64
        bad = self.path / "bad.json"
        bad.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "runtime code changed"):
            infer(bad, self.cohorts["cxr"], self.path/"bad_runtime", profile="synthetic")
        altered = copy.deepcopy(self.catalog)
        altered["runs"][0]["stages"] = altered["runs"][0]["stages"][:1]
        bad.write_text(json.dumps(altered))
        with self.assertRaisesRegex(ValueError, "every stage"):
            infer(bad, self.cohorts["cxr"], self.path/"bad_stages", profile="synthetic")

    def test_cache_byte_change_is_rejected(self):
        cache = self.path / "cxr_0_0.npy"
        np.save(cache, np.ones((224, 224), dtype=np.uint8))
        with self.assertRaisesRegex(ValueError, "missing/changed cache"):
            infer(self.catalog_path, self.cohorts["cxr"], self.path/"bad_cache", profile="synthetic")

    def test_fresh_cohort_adapter_connects_without_historical_assets(self):
        from test_external_data import DATA, cxr_fixture
        ground, labels = cxr_fixture(self.path / "official_shape")
        DATA.prepare_cxr(self.path / "official_shape", ground, labels, self.path / "prepared", cohort_profile="synthetic")
        result = infer(self.catalog_path, self.path / "prepared/cohort.json", self.path / "prepared_inference", profile="synthetic")
        self.assertEqual(result["records"], 2)
        self.assertEqual(result["images"], 3)
        with np.load(self.path / "prepared_inference/cohort.npz", allow_pickle=False) as data:
            self.assertEqual(data["valid_mask"][1].tolist(), [False]*5)
            self.assertEqual(len(data["patient_ids"]), 2)

    def test_dino_canonical_uses_its_own_architecture_runtime(self):
        sys.path.insert(0, str(ROOT / "experiments/runtime"))
        from materialize import expand_runtime
        expand_runtime("adaptation_and_robustness", self.path / "dino_runtime")
        code = self.path / "dino_runtime/validation/code/src"
        with runtime_modules(code) as (checkpoint, protocol):
            from remcil.models.config import ModelConfig, EncoderConfig, Tokenizer2DConfig, Tokenizer3DConfig
            from remcil.models.model import REMCILModel
            config = ModelConfig(EncoderConfig(embed_dim=4, depth=1, num_heads=1, mlp_ratio=2, layer_norm_eps=1e-6),
                                 Tokenizer2DConfig(image_size=224, patch_size=32, in_channels=1, embed_dim=4),
                                 Tokenizer3DConfig(volume_size=112, patch_size=16, in_channels=1, embed_dim=4), head_init_seed=7)
            torch.manual_seed(7)
            model = REMCILModel(config, 3)
            spec = protocol.ProtocolSpec.from_dict(self.spec_data)
            stages = []
            for name, width in (("T0", 3), ("T1", 5)):
                if model.head.num_classes != width:
                    model.expand_head(width)
                path = self.path / ("dino_"+name+".pt")
                payload = checkpoint.save_canonical_checkpoint(path, model=model, spec=spec, current_stage=name, model_init_seed=7, head_init_seed=7)
                stages.append(dict(stage=name, checkpoint=str(path), checkpoint_sha256=digest(path), model_state_sha256=payload["model_state_sha256"]))
        run = copy.deepcopy(self.catalog["runs"][0])
        run.update(run_id="DINO_selected", runtime=dict(code_path=str(code), code_sha256=runtime_fingerprint(code)), stages=stages)
        catalog = copy.deepcopy(self.catalog)
        catalog["runs"].append(run)
        path = self.path / "both_runtimes.json"
        path.write_text(json.dumps(catalog))
        result = infer(path, self.cohorts["cxr"], self.path/"dino_inference", profile="synthetic")
        self.assertEqual(set(result["runs"]), {"selected", "DINO_selected"})
        self.assertNotEqual(result["runs"]["selected"]["code_sha256"], result["runs"]["DINO_selected"]["code_sha256"])


if __name__ == "__main__":
    unittest.main()
