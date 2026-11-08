"""Synthetic end-to-end dev selection -> real checkpoint inference -> F/U analysis.

Uses the actual checkpoint loader, evaluation collector/writer, selection and
external functions. The only substitute is a two-record in-memory data loader;
there are no training updates, patient inputs or mocked model predictions.
"""
import csv
import json
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/external_evaluation"))
sys.path.insert(0, str(ROOT / "experiments/retention_analysis"))

try:
    import numpy as np
    import torch
    import pyarrow as pa
    import pyarrow.parquet as pq
    import test_external_inference as fixtures
    from inference import CLASSES, digest, infer, runtime_modules
    from export import export
    from internal import prepare
    from analyze import analyze
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch, NumPy, pandas and PyArrow required for the complete synthetic bridge")
class InternalExternalBridge(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.ExternalInferenceTests(methodName="test_actual_canonical_model_to_study_scan_and_paired_analysis")
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.path = self.fixture.path

    def prepare_development_artifacts(self):
        manifests = self.path / "internal_manifests"
        manifests.mkdir()
        spec_data = json.loads(json.dumps(self.fixture.spec_data))
        for stage in ("T0", "T1"):
            for source, prefix in (("native_2d", "mimic"), ("native_3d", "ctrate")):
                rows = [dict(patient_id=f"internal_p{i}", study_id=f"study{i}" if source == "native_2d" else "",
                             scan_id=f"scan{i}" if source == "native_3d" else "", stage_id=stage,
                             benchmark_split="dev", exclusion_reason="", selected_view="AP" if source == "native_2d" else "",
                             source_valid_label_mask="11111", global_target_vector=str(i)*5) for i in range(2)]
                name = f"{prefix}_{stage.lower()}_dev"
                path = manifests / (name+".parquet")
                pq.write_table(pa.Table.from_pylist(rows), path)
                spec_data["data_binding"]["manifest_sha256"][name] = digest(path)
        protocol_path = self.path / "bound_protocol.json"
        protocol_path.write_text(json.dumps(spec_data))
        run = self.path / "internal_run"
        (run / "checkpoints").mkdir(parents=True)
        evaluation = run / "dev_evaluation"
        with runtime_modules(self.fixture.code) as (checkpoint, protocol):
            from remcil.data.batch import BatchProvenance, SourceBatch
            from remcil.training.config import OptimizerConfig
            from remcil.training.runner import RunConfig
            from remcil.cli.evaluate import evaluate_checkpoints
            spec = protocol.ProtocolSpec.from_dict(spec_data)
            for stage in ("T0", "T1"):
                loaded = checkpoint.load_checkpoint(self.path / (stage+".pt"), expected_kind="canonical", expected_stage=stage)
                checkpoint.save_canonical_checkpoint(run/"checkpoints"/("canonical_"+stage+".pt"),
                    model=loaded.model, spec=spec, current_stage=stage, model_init_seed=7, head_init_seed=7)
            config = RunConfig(run_id="selected", output_dir=str(run), model_config=loaded.model_config,
                               optimizer=OptimizerConfig(), epochs_per_stage=1, model_init_seed=7, head_init_seed=7,
                               base_data_order_seed=7, device="cpu", run_tier="pilot")
            data_config = dict(provider="manifest", manifest_dir=str(manifests))
            plan_json = dict(schema_version=1, protocol=str(protocol_path), data=data_config,
                             run=dict(config.to_dict(), output_dir=str(run)))
            plan_path = self.path / "plan.json"
            plan_path.write_text(json.dumps(plan_json))

            class TinyManifestProvider:
                def dev_loaders(self, stage):
                    width = spec.cumulative_head_size(stage)
                    target = torch.tensor([[0.]*5, [1.]*5])
                    mask = torch.zeros((2, 5), dtype=torch.bool)
                    mask[:, :width] = True
                    result = {}
                    for source, shape in (("native_2d", (1, 224, 224)), ("native_3d", (1, 112, 112, 112))):
                        ids = tuple(("study" if source == "native_2d" else "scan") + str(i) for i in range(2))
                        provenance = BatchProvenance(sample_id=ids, patient_id=("internal_p0", "internal_p1"),
                                                     study_id=ids, source=(source, source), source_stage=(stage, stage), split=("dev", "dev"))
                        x = torch.stack([torch.full(shape, float(i)+.2) for i in range(2)])
                        result[source] = [SourceBatch(x, target, mask, provenance)]
                    return result

            # The public evaluator writes the actual standard prediction,
            # per-class, summary and provenance artifacts consumed by prepare().
            plan = SimpleNamespace(spec=spec, config=config, data=data_config, protocol_path=str(protocol_path),
                                   build_provider=lambda: TinyManifestProvider())
            # The frozen Linux provenance helper reads /proc/self/cmdline.
            # Replace only that OS metadata probe on macOS; model/data/evaluator
            # calculations and all written scientific records remain real.
            with patch("remcil.cli.evaluate.environment", return_value={"synthetic_test": True, "torch": torch.__version__}):
                evaluate_checkpoints(plan, run, evaluation, split="dev")
        manifest = dict(schema_version=1, partition="internal_development",
                        conditions=[dict(name="tiny", config_keys=["mas"], seeds=[7], epsilon=.02)],
                        runs=[dict(run_id="selected", config_key="mas", seed=7, plan=str(plan_path), code_path=str(self.fixture.code),
                                   run_directory=str(run), evaluation_directory=str(evaluation), candidate_sets=["tiny"])])
        path = self.path / "internal_input.json"
        path.write_text(json.dumps(manifest))
        return path, evaluation

    def test_actual_internal_development_to_external_policy_analysis(self):
        manifest, evaluation = self.prepare_development_artifacts()
        frozen = self.path / "frozen"
        result = prepare(manifest, frozen)
        self.assertEqual(result["candidate_runs"], 1)
        self.assertEqual(result["paired_comparisons"], 1)
        self.assertFalse(result["test_predictions_read"])
        selection = json.loads((frozen/"selection.json").read_text())
        self.assertEqual(selection["pairs"], [dict(pool="tiny", seed=7, A="selected", C="selected")])
        with (frozen/"candidate_scores.csv").open() as stream:
            candidate = next(csv.DictReader(stream))
        self.assertAlmostEqual(float(candidate["dev_Fws"]), 0.)
        indices = []
        for source in ("cxr", "ct"):
            destination = self.path / ("bridge_"+source)
            infer(frozen/"catalog.json", self.fixture.cohorts[source], destination, profile="synthetic")
            indices.append(destination/"index.json")
        configuration = export(indices, frozen/"selection.json", frozen/"thresholds.json", self.path/"export", profile="synthetic")
        analyze(configuration, self.path/"export", self.path/"paired", 100)
        with (self.path/"paired/paired_metrics.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(rows)
        self.assertTrue(all(float(row["estimate"]) == 0 for row in rows))
        for source in ("cxr", "ct"):
            fixed, updated = [configuration["sources"][source]["runs"]["r000_"+policy] for policy in ("F", "U")]
            self.assertEqual(fixed["first_thresholds"], updated["first_thresholds"])
            self.assertEqual(fixed["first"], updated["first"])
        # A substituted non-dev split is rejected before making new choices.
        target = evaluation / "dev_T0.parquet"
        table = pq.read_table(target)
        index = table.schema.get_field_index("split")
        pq.write_table(table.set_column(index, "split", pa.array(["test"]*len(table))), target)
        with self.assertRaisesRegex(ValueError, "development|Development|prediction|Prediction"):
            prepare(manifest, self.path/"bad_selection")


if __name__ == "__main__":
    unittest.main()
