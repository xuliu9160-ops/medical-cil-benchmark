"""Held-out locks, full selection coverage and test-manifest semantics."""
import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'experiments/retention_analysis'))
try:
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    import internal
    import internal_test
    import test_internal_selection as fixtures
except ImportError:
    internal_test = None


@unittest.skipIf(internal_test is None, 'NumPy and PyArrow required')
class InternalTestLocks(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.InternalSelectionTests()
        self.fixture.setUp()
        self.addCleanup(self.fixture.tearDown)
        self.root = self.fixture.root

    def test_all_selected_models_are_locked_beyond_external_subset(self):
        first = self.fixture.make_run('a')
        second = self.fixture.make_run('b', forget=True)
        second['candidate_sets'].append('internal-only')
        path = self.fixture.input([first, second])
        manifest = internal.read(path)
        manifest['conditions'].append(dict(name='internal-only', config_keys=['b'], seeds=[7], epsilon=.02))
        self.fixture.save(path, manifest)
        output = self.root / 'selection'
        internal.prepare(path, output, external_conditions=['fixture'])
        selection, assets, lock = internal_test.load_lock(output / 'selection.json')
        self.assertEqual(set(assets), {'a', 'b'})
        self.assertEqual([r['run_id'] for r in internal.read(output / 'catalog.json')['runs']], ['a'])
        decisions = [r for r in selection['decisions'] if r['condition'] == 'internal-only']
        self.assertEqual([(r['rule'], r['status'], r['run_id']) for r in decisions],
                         [('A', 'SELECTED', 'b'), ('C', 'NO_FEASIBLE', None)])
        self.assertEqual(len(internal.read(output / 'internal_test_catalog.json')['candidates']), 2)
        self.assertEqual(lock['input_identity_sha256'], internal.sha(output / 'input_identity.json'))

    def test_modified_unselected_development_input_is_rejected(self):
        first, second = self.fixture.make_run('a'), self.fixture.make_run('b', forget=True)
        output = self.root / 'selection'
        internal.prepare(self.fixture.input([first, second]), output)
        self.assertEqual(set(internal_test.load_lock(output / 'selection.json')[1]), {'a'})
        report = Path(second['run_directory']) / 'reports/stage_T0.json'
        report.write_text(report.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'Development input changed'):
            internal_test.load_lock(output / 'selection.json')

    def test_changed_selected_checkpoint_or_catalog_is_rejected(self):
        row = self.fixture.make_run()
        output = self.root / 'selection'
        internal.prepare(self.fixture.input([row]), output)
        path = Path(row['run_directory']) / 'checkpoints/canonical_T0.pt'
        original = path.read_bytes(); path.write_bytes(original + b'changed')
        with self.assertRaisesRegex(ValueError, 'checkpoint changed'):
            internal_test.load_lock(output / 'selection.json')
        path.write_bytes(original)
        path = output / 'internal_test_catalog.json'
        path.write_text(path.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'catalog changed'):
            internal_test.load_lock(output / 'selection.json')

    def test_thirty_problem_lock_retains_sixty_decisions_and_deduplicates_models(self):
        first, second = self.fixture.make_run('a'), self.fixture.make_run('b', forget=True)
        first['candidate_sets'] = [f'problem{i}' for i in range(22)]
        second['candidate_sets'] = [f'problem{i}' for i in range(30)]
        path = self.root / 'runs.json'
        self.fixture.save(path, dict(schema_version=1, partition='internal_development', runs=[first, second],
            conditions=[dict(name=f'problem{i}', config_keys=['a', 'b'] if i < 22 else ['b'],
                             seeds=[7], epsilon=.02) for i in range(30)]))
        output = self.root / 'selection'
        internal.prepare(path, output, external_conditions=['problem0'])
        selection, assets, _ = internal_test.load_lock(output / 'selection.json')
        self.assertEqual(len(selection['decisions']), 60)
        self.assertEqual(sum(r['status'] == 'NO_FEASIBLE' for r in selection['decisions']), 8)
        self.assertEqual(set(assets), {'a', 'b'})
        # A run cannot be relabelled as another configuration while keeping the
        # checkpoint catalog unchanged, even when both run IDs are in it.
        selection['decisions'][0]['run_id'] = 'b'
        self.fixture.save(output / 'selection.json', selection)
        with self.assertRaisesRegex(ValueError, 'membership mismatch'):
            internal_test.load_lock(output / 'selection.json')

    def test_fixed_test_manifest_uses_each_cumulative_head(self):
        row = self.fixture.make_run()
        protocol = copy.deepcopy(self.fixture.protocol)
        for source, (_, prefix) in internal.SOURCES.items():
            rows = pq.read_table(self.fixture.manifests / f'{prefix}_t1_dev.parquet').to_pylist()
            for value in rows:
                value['benchmark_split'] = 'test'
            name = 'mimic_silver_test' if source == 'native_2d' else 'ctrate_test'
            path = self.fixture.manifests / (name + '.parquet')
            pq.write_table(pa.Table.from_pylist(rows), path)
            protocol['data_binding']['manifest_sha256'][name] = internal.sha(path)
        predictions = Path(row['run_directory']) / 'predictions/dev_T0.parquet'
        rows = pq.read_table(predictions).to_pylist()
        for value in rows:
            value['split'] = 'test'
        target = self.root / 'test_T0.parquet'
        pq.write_table(pa.Table.from_pylist(rows), target)
        data, bound = internal.load_stage(target, protocol, 'T0', self.fixture.manifests, split='test')
        self.assertEqual(set(bound), {'mimic_silver_test', 'ctrate_test'})
        self.assertEqual(data['native_2d']['y'].shape, (5, 3))
        self.assertEqual(int(data['native_2d']['mask'].sum()), 12)
        rows[0]['valid_masks'][0] = False
        pq.write_table(pa.Table.from_pylist(rows), target)
        with self.assertRaisesRegex(ValueError, 'targets/masks'):
            internal.load_stage(target, protocol, 'T0', self.fixture.manifests, split='test')
        with self.assertRaisesRegex(ValueError, 'Only development'):
            internal.load_stage(target, protocol, 'T0', self.fixture.manifests)

    def test_thirty_problems_keep_infeasible_denominators_without_historical_assertions(self):
        rows = []
        for i in range(30):
            value = dict(A_status='SELECTED', C_status='SELECTED' if i < 23 else 'NO_FEASIBLE',
                         A_test_Fws=.08 if i < 7 else .02)
            if i < 23:
                value.update(C_test_Fws=.06 if i < 2 else 0.,
                             test_Fws_reduction_pp=100*((.08 if i < 7 else .02)-(.06 if i < 2 else 0.)),
                             test_mAP_cost_pp=.3)
            rows.append(value)
        summary = internal_test.summarize(rows)
        self.assertEqual(summary['problems'], 30)
        self.assertEqual(summary['averaged_test_loss_gt_5pp'], 7)
        self.assertEqual(summary['constrained_feasible'], 23)
        self.assertEqual(summary['constrained_test_loss_gt_5pp'], 2)
        self.assertEqual(summary['paired_problems'], 23)
        self.assertAlmostEqual(summary['mean_test_Fws_reduction_pp'], 76/23)
        self.assertAlmostEqual(summary['mean_test_mAP_cost_pp'], .3)


if __name__ == '__main__':
    unittest.main()
