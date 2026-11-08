"""CPU tests for fresh-run identities and preparation; no model or patient data."""
import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys
import tempfile
import types
import unittest

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / 'experiments/baselines/tools'
sys.path.insert(0, str(TOOLS))
import local_run
_source_spec = importlib.util.spec_from_file_location('test_template_sources', ROOT / 'experiments/runtime/materialize.py')
_sources = importlib.util.module_from_spec(_source_spec)
_source_spec.loader.exec_module(_sources)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


class LocalRunTests(unittest.TestCase):
    def test_protocol_semantics_and_file_hashes(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            manifest = root / 'm.parquet'
            manifest.write_bytes(b'synthetic file identity, not a real Parquet')
            protocol = {'schema_version': 2, 'supervision_policy': 'introduced_only',
                        'sources': ['cxr', 'ct'], 'global_classes': ['CM', 'PE'],
                        'stages': [{'name': 'T0'}], 'source_sampling': {'weights': [.5, .5]},
                        'data_binding': {'manifest_sha256': {'m': local_run.digest(manifest)},
                                         'label_version': 'v', 'preprocessing_version': 'p'}}
            old = root / 'old.json'; new = root / 'new.json'
            save(old, protocol); save(new, protocol)
            self.assertEqual(local_run.validate_protocol(old, new, root), local_run.digest(new))
            changed = json.loads(new.read_text()); changed['global_classes'].reverse(); save(new, changed)
            with self.assertRaisesRegex(ValueError, 'global_classes'):
                local_run.validate_protocol(old, new, root)
            save(new, protocol); manifest.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'hash mismatch'):
                local_run.validate_protocol(old, new, root)

    def test_bound_assets_cannot_be_replaced(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve(); checkpoint = root / 'T0.pt'; checkpoint.write_bytes(b'synthetic')
            identity = root / 'identity.json'
            save(identity, {'status': 'VERIFIED_LOCAL_T0', 'files': {str(checkpoint): local_run.digest(checkpoint)}})
            local_run.verified_identity(identity)
            checkpoint.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'asset changed'):
                local_run.verified_identity(identity)

    def test_local_collection_binds_once_and_continuation_must_match(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            runtime = types.ModuleType('runtime')
            runtime.B = root; runtime.read = local_run.read
            runtime.write = lambda p, value: save(Path(p), value)
            old = sys.modules.get('runtime'); sys.modules['runtime'] = runtime
            try:
                path = _sources.template_path('baselines', local_run.REL / 'scripts/revision_guards.py')
                spec = importlib.util.spec_from_file_location('test_revision_guard', path)
                guard = importlib.util.module_from_spec(spec); spec.loader.exec_module(guard)
                job = {'kind': 't0', 'family': 'four', 'seed': 2028, 'run_id': 'local', 'reproduction_mode': 'local'}
                guard.check_t0(job, 'a' * 64, root / 'capture')
                guard.check_t0(job, 'a' * 64, root / 'capture')
                with self.assertRaisesRegex(RuntimeError, 'mismatch'):
                    guard.check_t0(job, 'b' * 64, root / 'capture')
                continuation = dict(job, kind='cil', method='si', run_id='si')
                with self.assertRaisesRegex(RuntimeError, 'verified local T0'):
                    guard.check_t0(continuation, 'a' * 64, root / 'si')
                continuation['expected_t0_hash'] = 'a' * 64
                guard.check_t0(continuation, 'a' * 64, root / 'si')
            finally:
                if old is None:sys.modules.pop('runtime', None)
                else:sys.modules['runtime'] = old

    def test_create_lock_preserves_inode(self):
        """Exercise the actual lease function up to a mocked device inventory."""
        with tempfile.TemporaryDirectory() as d:
            root = Path(d).resolve()
            path = _sources.template_path('baselines', 'midl_validation_round2/20261006T142459Z/scripts/common.py')
            spec = importlib.util.spec_from_file_location('test_round2_common', path)
            mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
            mod.P = root; mod.R = root; mod.GPU_INDEX = 0; mod.UUID = 'GPU-test'
            original = mod.subprocess.check_output
            mod.subprocess.check_output = lambda *a, **k: '0, GPU-test, Synthetic, 24000'
            try:
                first = mod.gpu_lease(); inode = Path(first.name).stat().st_ino if isinstance(first.name, str) else __import__('os').fstat(first.fileno()).st_ino
                first.close()
                second = mod.gpu_lease()
                self.assertEqual(__import__('os').fstat(second.fileno()).st_ino, inode)
                second.close()
            finally:
                mod.subprocess.check_output = original

class MaterializedPreparationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import subprocess
        cls.tmp = tempfile.TemporaryDirectory()
        cls.root = Path(cls.tmp.name).resolve()
        cls.workspace = cls.root / 'workspace'
        config = read_config = json.loads((ROOT / 'experiments/baselines/paths.example.json').read_text())
        for key in config:
            config[key] = str(cls.root / key.lower())
        config['PYTHON'] = sys.executable
        config['GPU0_UUID'] = 'GPU-test-0'; config['GPU1_UUID'] = 'GPU-test-1'
        save(cls.root / 'paths.json', config)
        subprocess.run([sys.executable, str(TOOLS / 'materialize.py'), '--config',
                        str(cls.root / 'paths.json'), '--output', str(cls.workspace)],
                       check=True, stdout=subprocess.PIPE, text=True)
        protocol = json.loads((cls.workspace / 'MD-MCIL/data/benchmark_v0.2.0/protocol.json').read_text())
        cls.manifests = cls.root / 'data/benchmark_v0.2.0/manifests'
        rows = []
        for name, original_sha in protocol['data_binding']['manifest_sha256'].items():
            path = cls.manifests / (name + '.parquet'); path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(('synthetic preparation-only fixture ' + name).encode())
            sha = local_run.digest(path); protocol['data_binding']['manifest_sha256'][name] = sha
            rows.append({'path': str(path.relative_to(cls.root / 'data')), 'sha256': sha,
                         'original_sha256': original_sha, 'membership_order_masks_exclusions': 'verified'})
        cls.protocol = cls.manifests.parent / 'protocol.json'; save(cls.protocol, protocol)
        cls.receipt = cls.root / 'data/preparation.json'
        save(cls.receipt, {'status': 'PREPARED', 'no_resampling': True, 'manifests': rows})

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def args(self, name):
        return types.SimpleNamespace(workspace=self.workspace, protocol=self.protocol,
            data_receipt=self.receipt, manifests=self.manifests, cache=self.root / 'cache',
            output=self.root / name, gpu=0, gpu_uuid='GPU-test-0', family='four', seed=2028)

    def fake_identity(self, capture_dir, method='isbi_t0_capture'):
        checkpoint = self.root / ('synthetic_' + method + '.pt'); checkpoint.write_bytes(b'synthetic')
        path = self.root / ('synthetic_identity_' + method + '.json')
        save(path, {'status': 'VERIFIED_LOCAL_T0', 'checkpoint': str(checkpoint),
             'plan': str(capture_dir / 'plan.json'), 'seed': 2028, 'family': 'four',
             'method': method, 'model_sha256': 'a' * 64, 'merged_state_sha256': 'b' * 64,
             'static_state_sha256': 'c' * 64, 'updates': 9050,
             'collected_methods': ['er', 'derpp', 'si', 'mir'],
             'manifest_sha256': local_run.read(self.protocol)['data_binding']['manifest_sha256'],
             'files': {str(checkpoint): local_run.digest(checkpoint)}})
        return path

    def test_fresh_capture_and_continuation_preserve_strategy(self):
        with contextlib.redirect_stdout(io.StringIO()):
            a = self.args('capture_method'); local_run.capture(a)
            identity = self.fake_identity(a.output)
            for method, mode in [('si', 'collected'), ('mas', None), ('lwf', None)]:
                args = self.args('method_' + method)
                args.template = 'isbi_four_U_' + method + '_all_s2028'
                args.t0_identity = identity; local_run.method(args)
                job = local_run.read(args.output / 'job.json')
                self.assertEqual(job['expected_t0_hash'], 'a' * 64)
                self.assertEqual(job.get('state_mode'), mode)
                if mode == 'collected':self.assertIn('t0_source', job)
                else:self.assertNotIn('t0_source', job)
                self.assertNotIn('reference_path', job)

    def test_three_seed_capture_preparation(self):
        with contextlib.redirect_stdout(io.StringIO()):
            for seed in [2027, 2028, 2029]:
                args = self.args('capture_' + str(seed)); args.seed = seed
                local_run.capture(args)
                job = local_run.read(args.output / 'job.json'); plan = local_run.read(args.output / 'plan.json')
                self.assertEqual(plan['run']['model_init_seed'], seed)
                self.assertEqual(job['seed'], seed)
                self.assertEqual(job['expected_updates'], [9050])
                self.assertEqual(job['capture_methods']['derpp']['method_hyperparameters']['reservoir_seed'], seed * 10000 + 1)

    def test_strength_requires_matching_complete_method(self):
        with contextlib.redirect_stdout(io.StringIO()):
            capture = self.args('capture_strength'); local_run.capture(capture)
            args = self.args('strength'); args.name = 'ewc_low_s2028'
            args.t0_identity = self.fake_identity(capture.output)
            with self.assertRaisesRegex(ValueError, 'same method and seed'):
                local_run.strength(args)
            args.t0_identity = self.fake_identity(capture.output, 'ewc')
            local_run.strength(args)
            job = local_run.read(args.output / 'job.json')
            self.assertEqual(job['strength'], 3000.)
            self.assertFalse(job['test_enabled'])
            self.assertEqual(job['expected_merged_state_hash'], 'b' * 64)

    def test_source_snapshot_tracks_only_declared_public_code(self):
        import subprocess
        code = self.workspace / 'MD-MCIL/code/new-baselines-snapshot-20260919-r1'
        (code / 'private_runtime.json').write_text('synthetic private metadata must stay untracked')
        args = types.SimpleNamespace(workspace=self.workspace, code=code)
        with contextlib.redirect_stdout(io.StringIO()):
            local_run.snapshot_code(args)
            local_run.snapshot_code(args)
        tracked = subprocess.check_output(['git', '-C', str(code), 'ls-files'], text=True).splitlines()
        self.assertNotIn('private_runtime.json', tracked)
        self.assertIn('src/remcil/training/runner.py', tracked)
        self.assertFalse(subprocess.check_output(['git', '-C', str(code), 'status', '--porcelain'], text=True))
        source = code / 'src/remcil/training/runner.py'
        source.write_text(source.read_text() + '\n# changed fixture\n')
        with self.assertRaisesRegex(ValueError, 'dirty'):
            local_run.snapshot_code(args)

    def test_all_main_candidates_have_preparable_original_recipes(self):
        from local_recipes import BASE_METHODS, method_for, job_recipe
        from local_matrix import build
        matrix_args = self.args('full_matrix')
        with contextlib.redirect_stdout(io.StringIO()):
            matrix = build(matrix_args, ROOT)
        self.assertEqual(len(matrix['runs']), 60)
        self.assertEqual(len([r for r in matrix['runs'] if 'Pool 14' in r['candidate_sets']]), 42)
        for seed in (2027, 2028, 2029):
            capture_args = self.args('full_capture_' + str(seed)); capture_args.seed = seed
            with contextlib.redirect_stdout(io.StringIO()):local_run.capture(capture_args)
            checkpoint = self.root / f'full_synthetic_s{seed}.pt'; checkpoint.write_bytes(b'synthetic T0 contract')
            for key in BASE_METHODS:
                args = self.args(f'full_{key}_s{seed}')
                args.template = f'isbi_four_U_{key}_all_s{seed}'
                recipe = job_recipe(self.workspace, args.template)
                adapter = method_for(recipe)['method']
                identity = self.root / f'full_{key}_s{seed}_identity.json'
                save(identity, {'status':'VERIFIED_LOCAL_T0','seed':seed,'method':adapter,
                    'plan':str(capture_args.output/'plan.json'),'model_sha256':'a'*64,
                    'merged_state_sha256':'b'*64,'static_state_sha256':'c'*64,'updates':9050,
                    'checkpoint':str(checkpoint),'collected_methods':['er','derpp','si','mir'],
                    'manifest_sha256':local_run.read(self.protocol)['data_binding']['manifest_sha256'],
                    'files':{str(checkpoint):local_run.digest(checkpoint)}})
                args.t0_identity = identity
                with contextlib.redirect_stdout(io.StringIO()):local_run.method(args)
                output = local_run.read(args.output/'method.json')
                self.assertEqual(output['method'], adapter)
                plan = local_run.read(args.output/'plan.json')
                self.assertEqual(plan['run']['model_init_seed'], seed)
            for method in ('ewc','si','lwf'):
                for point in ('low','high'):
                    args=self.args(f'full_{method}_{point}_s{seed}')
                    args.name=f'{method}_{point}_s{seed}'
                    args.t0_identity=self.root/f'full_{method}_s{seed}_identity.json'
                    with contextlib.redirect_stdout(io.StringIO()):local_run.strength(args)
                    job=local_run.read(args.output/'job.json')
                    self.assertFalse(job['test_enabled'])
                    self.assertEqual(job['seed'],seed)



if __name__ == '__main__':
    unittest.main()
