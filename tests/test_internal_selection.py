"""Synthetic Parquets exercise new-run selection, masks and threshold locking."""
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/retention_analysis'))
try:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import internal
except ImportError:
    internal = None


@unittest.skipIf(internal is None, 'NumPy and PyArrow required')
class InternalSelectionTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        self.manifests = self.root / 'manifests'
        self.manifests.mkdir()
        self.protocol = {'global_classes': internal.CLASSES,
            'stages': [{'name': 'T0', 'introduced_classes': internal.CLASSES[:3],
                        'supervised_classes_by_source': {s: internal.CLASSES[:3] for s in internal.SOURCES}},
                       {'name': 'T1', 'introduced_classes': internal.CLASSES[3:],
                        'supervised_classes_by_source': {s: internal.CLASSES[3:] for s in internal.SOURCES}}],
            'data_binding': {'manifest_sha256': {}}}
        for stage in ('T0', 'T1'):
            for source, (_, prefix) in internal.SOURCES.items():
                rows = []
                for i in range(5):
                    rows.append({'scan_id': f's{i}' if source == 'native_3d' else '', 'study_id': f's{i}',
                                 'patient_id': f'p{i}', 'stage_id': stage, 'benchmark_split': 'dev',
                                 'source_valid_label_mask': '11111' if i < 4 else '00000',
                                 'global_target_vector': ('0' if i < 2 else '1') * 5,
                                 'selected_view': 'PA', 'exclusion_reason': ''})
                name = f'{prefix}_{stage.lower()}_dev'
                path = self.manifests / (name + '.parquet')
                pq.write_table(pa.Table.from_pylist(rows), path)
                self.protocol['data_binding']['manifest_sha256'][name] = internal.sha(path)
        self.protocol_path = self.root / 'protocol.json'
        self.save(self.protocol_path, self.protocol)

    def tearDown(self):
        self.tmp.cleanup()

    def save(self, path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    def make_run(self, name='a', *, forget=False):
        directory = self.root / name
        for folder in ('predictions', 'checkpoints', 'reports'):
            (directory / folder).mkdir(parents=True)
        for stage, width in (('T0', 3), ('T1', 5)):
            records = []
            for source in internal.SOURCES:
                for i in range(5):
                    probabilities = [.1, .2, .8, .9, .4] if stage == 'T0' else [.2, .3, .7, .8, .4]
                    p = np.full(width, probabilities[i])
                    if forget and stage == 'T1':
                        p[1] = 1 - probabilities[i]
                    records.append({'sample_id': internal.anonymize(source, f's{i}'),
                                    'patient_id': internal.anonymize(source, f'p{i}'),
                                    'source': source, 'split': 'dev', 'stage': stage, 'checkpoint_stage': stage,
                                    'class_ids': list(range(width)), 'logits': np.log(p / (1-p)).tolist(),
                                    'probabilities': p.tolist(), 'targets': [int(i >= 2) if i < 4 else 0] * width,
                                    'valid_masks': [i < 4] * width})
            pq.write_table(pa.Table.from_pylist(records), directory / 'predictions' / f'dev_{stage}.parquet')
            # Opaque files test asset binding here; real checkpoint loading is
            # covered separately by test_internal_external_bridge.py.
            (directory / 'checkpoints' / f'canonical_{stage}.pt').write_bytes(('synthetic-' + stage).encode())
            self.save(directory / 'reports' / f'stage_{stage}.json', {'canonical_model_state_sha256': 'a' * 64,
                'dev_evaluation': {'stage': stage, 'per_class': [
                    {'class_index': j, 'per_source': {s: (5/12 if forget and stage == 'T1' and j == 1 else 1.)
                                                      for s in internal.SOURCES}} for j in range(width)]}})
        plan = directory / 'plan.json'
        self.save(plan, {'protocol': str(self.protocol_path), 'data': {'manifest_dir': str(self.manifests)},
                         'run': {'run_id': name, 'model_init_seed': 7, 'head_init_seed': 7}})
        self.save(directory / 'run_manifest.json', {'run_id': name,
            'config': {'run_id': name, 'model_init_seed': 7, 'head_init_seed': 7},
            'protocol_snapshot': self.protocol, 'stage_anchors': {'T0': 'a' * 64, 'T1': 'a' * 64},
            'stages': [{'stage': s} for s in ('T0', 'T1')]})
        return {'run_id': name, 'config_key': name, 'seed': 7, 'plan': str(plan),
                'run_directory': str(directory), 'code_path': str(ROOT / 'experiments/runtime/base'),
                'candidate_sets': ['fixture']}

    def input(self, rows):
        path = self.root / 'runs.json'
        self.save(path, {'schema_version': 1, 'partition': 'internal_development', 'runs': rows,
                         'conditions': [{'name': 'fixture', 'config_keys': [r['config_key'] for r in rows],
                                         'seeds': [7], 'epsilon': .02}]})
        return path

    def test_known_selection_thresholds_and_all_masked_members(self):
        row = self.make_run()
        loaded = internal.load_run(row, self.root, keep_data=True)
        self.assertEqual(loaded['dev_mAP'], 1.)
        self.assertEqual(loaded['dev_Fws'], 0.)
        self.assertEqual(len(loaded['_data']['T1']['native_2d']['ids']), 5)
        out = self.root / 'frozen'
        result = internal.prepare(self.input([row]), out)
        self.assertEqual(result['paired_comparisons'], 1)
        self.assertFalse(result['test_predictions_read'])
        from selection import load_candidates
        self.assertEqual(load_candidates(out / 'candidate_scores.csv')[0]['candidate_sets'], ['fixture'])
        thresholds = internal.read(out / 'thresholds.json')['sources']['cxr']['a']['criteria']['sensitivity90']
        self.assertAlmostEqual(thresholds['first_thresholds']['Cardiomegaly'], .8)
        self.assertAlmostEqual(thresholds['final_thresholds']['Cardiomegaly'], .7)
        with np.load(out / 'internal_predictions/0/cxr.npz') as data:
            self.assertEqual(data['targets'].shape, (5, 5))
            self.assertEqual(data['valid_mask'].sum(), 20)

    def test_no_feasible_choice_is_preserved_without_fallback(self):
        row = self.make_run(forget=True)
        out = self.root / 'infeasible'
        result = internal.prepare(self.input([row]), out)
        self.assertEqual(result['paired_comparisons'], 0)
        selection = internal.read(out / 'selection.json')
        self.assertEqual(selection['pairs'], [])
        self.assertEqual(selection['decisions'][1]['status'], 'NO_FEASIBLE')
        self.assertIsNone(selection['decisions'][1]['config_key'])

    def test_external_subset_keeps_all_internal_decisions(self):
        row = self.make_run()
        row['candidate_sets'].append('internal-only')
        path = self.input([row]); manifest = internal.read(path)
        extra = copy.deepcopy(manifest['conditions'][0]); extra['name'] = 'internal-only'
        manifest['conditions'].append(extra); self.save(path, manifest)
        out = self.root / 'subset'
        result = internal.prepare(path, out, external_conditions=['fixture'], averaged_criterion='max_source_balanced_AP')
        self.assertEqual(result['decisions'], 4)
        self.assertEqual(result['paired_comparisons'], 1)
        selection = internal.read(out / 'selection.json')
        self.assertEqual(selection['averaged_criterion'], 'max_source_balanced_AP')
        self.assertEqual(selection['decisions'][0]['objective'], 'dev_source_balanced_AP')

    def test_wrong_run_or_copied_stage_report_is_rejected(self):
        row = self.make_run()
        path = Path(row['run_directory']) / 'run_manifest.json'
        manifest = internal.read(path); manifest['config']['model_init_seed'] = 8
        self.save(path, manifest)
        with self.assertRaisesRegex(ValueError, 'identity differs from plan'):
            internal.load_run(row, self.root)
        manifest['config']['model_init_seed'] = 7; self.save(path, manifest)
        report_path = Path(row['run_directory']) / 'reports/stage_T0.json'
        report = internal.read(report_path)
        report['dev_evaluation']['per_class'][0]['per_source']['native_2d'] = .5
        self.save(report_path, report)
        with self.assertRaisesRegex(ValueError, 'disagree with their original stage report'):
            internal.load_run(row, self.root)

    def test_evaluation_masks_include_future_source_supervision(self):
        row = self.make_run()
        delayed = copy.deepcopy(self.protocol)
        delayed['stages'][0]['supervised_classes_by_source']['native_2d'].remove('Cardiomegaly')
        delayed['stages'][1]['supervised_classes_by_source']['native_2d'].append('Cardiomegaly')
        data, _ = internal.load_stage(Path(row['run_directory']) / 'predictions/dev_T0.parquet', delayed, 'T0', self.manifests)
        self.assertEqual(data['native_2d']['mask'][:, 1].sum(), 4)

    def test_test_split_and_silently_changed_masks_are_rejected(self):
        row = self.make_run()
        path = Path(row['run_directory']) / 'predictions/dev_T0.parquet'
        records = pq.read_table(path).to_pylist()
        original = copy.deepcopy(records)
        records[0]['split'] = 'test'
        pq.write_table(pa.Table.from_pylist(records), path)
        with self.assertRaisesRegex(ValueError, 'Only development'):
            internal.load_run(row, self.root)
        records = original
        records[0]['valid_masks'][1] = False
        pq.write_table(pa.Table.from_pylist(records), path)
        with self.assertRaisesRegex(ValueError, 'targets/masks'):
            internal.load_run(row, self.root)

    def test_candidates_cannot_compare_different_populations(self):
        first, second = self.make_run('a'), self.make_run('b')
        other = self.root / 'other_manifests'; other.mkdir()
        protocol = copy.deepcopy(self.protocol)
        for path in self.manifests.glob('*.parquet'):
            rows = pq.read_table(path).to_pylist()
            rows[0]['patient_id'] = 'changed-patient'
            new = other / path.name
            pq.write_table(pa.Table.from_pylist(rows), new)
            protocol['data_binding']['manifest_sha256'][path.stem] = internal.sha(new)
        other_protocol = self.root / 'other_protocol.json'; self.save(other_protocol, protocol)
        plan = internal.read(second['plan']); plan['protocol'] = str(other_protocol); plan['data']['manifest_dir'] = str(other)
        self.save(Path(second['plan']), plan)
        manifest_path = Path(second['run_directory']) / 'run_manifest.json'
        manifest = internal.read(manifest_path); manifest['protocol_snapshot'] = protocol
        self.save(manifest_path, manifest)
        for path in (Path(second['run_directory']) / 'predictions').glob('*.parquet'):
            records = pq.read_table(path).to_pylist()
            for record in records:
                if record['sample_id'] == internal.anonymize(record['source'], 's0'):
                    record['patient_id'] = internal.anonymize(record['source'], 'changed-patient')
            pq.write_table(pa.Table.from_pylist(records), path)
        with self.assertRaisesRegex(ValueError, 'share development cohorts'):
            internal.prepare(self.input([first, second]), self.root / 'bad')


if __name__ == '__main__':
    unittest.main()
