"""Shared source storage must preserve version boundaries and reject corruption."""
import importlib.util
import json
import shutil
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
STORE = ROOT / 'experiments/runtime'


def load(path):
    spec = importlib.util.spec_from_file_location('source_expander', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class SourceVersionsTest(unittest.TestCase):
    def test_all_declared_versions_expand_without_extra_modules(self):
        catalog = json.loads((STORE / 'catalog.json').read_text())
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            for package, mounts in catalog['mounts'].items():
                load(STORE / 'materialize.py').expand_runtime(package, out / package)
                for mount, version in mounts.items():
                    target = out / package / mount
                    actual = {str(p.relative_to(target)) for p in target.rglob('*') if p.is_file()}
                    self.assertEqual(actual, set(catalog['versions'][version]['files']))

    def test_corrupt_source_is_rejected_before_writing_any_runtime(self):
        with tempfile.TemporaryDirectory() as directory:
            copied = Path(directory) / 'sources'
            shutil.copytree(STORE, copied, ignore=shutil.ignore_patterns('__pycache__'))
            catalog = json.loads((copied / 'catalog.json').read_text())
            mount = next(iter(catalog['mounts']['baselines'].values()))
            version = catalog['versions'][mount]
            relative = version['files'][0]
            source = version['overrides'].get(relative, 'base/remcil/' + relative)
            (copied / source).write_text('# corrupt source\n')
            output = Path(directory) / 'output'
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load(copied / 'materialize.py').expand_runtime('baselines', output)
            self.assertFalse(output.exists())

    def test_existing_runtime_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory)
            module = load(STORE / 'materialize.py')
            module.expand_runtime('nine_stage', output)
            with self.assertRaises(FileExistsError):
                module.expand_runtime('nine_stage', output)


if __name__ == '__main__':
    unittest.main()
