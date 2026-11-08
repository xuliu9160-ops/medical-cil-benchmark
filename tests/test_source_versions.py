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


class SharedTemplatesTest(unittest.TestCase):
    def test_shared_files_restore_original_paths_bytes_and_modes(self):
        import hashlib
        import stat
        catalog = json.loads((STORE / 'template_catalog.json').read_text())
        module = load(STORE / 'materialize.py')
        with tempfile.TemporaryDirectory() as directory:
            for package, records in catalog['packages'].items():
                output = Path(directory) / package
                module.expand_templates(package, output)
                for relative, record in records.items():
                    restored = output / relative
                    self.assertEqual(hashlib.sha256(restored.read_bytes()).hexdigest(),
                                     catalog['sources'][record['source']])
                    self.assertEqual(stat.S_IMODE(restored.stat().st_mode), record['mode'])
                    self.assertEqual(restored.read_bytes(), module.template_path(package, relative).read_bytes())
                with self.assertRaises(FileExistsError):
                    module.expand_templates(package, output)

    def test_shared_corruption_is_rejected_before_workspace_creation(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / 'runtime'
            shutil.copytree(STORE, store, ignore=shutil.ignore_patterns('__pycache__'))
            catalog = json.loads((store / 'template_catalog.json').read_text())
            package = next(name for name, records in catalog['packages'].items() if records)
            record = next(iter(catalog['packages'][package].values()))
            (store / 'template_files' / record['source']).write_bytes(b'corrupt')
            output = Path(directory) / 'workspace'
            with self.assertRaisesRegex(ValueError, 'checksum mismatch'):
                load(store / 'materialize.py').expand_templates(package, output)
            self.assertFalse(output.exists())

    def test_duplicate_inline_copy_and_escaping_path_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            store = Path(directory) / 'runtime'
            shutil.copytree(STORE, store, ignore=shutil.ignore_patterns('__pycache__'))
            catalog = json.loads((store / 'template_catalog.json').read_text())
            package = next(name for name, records in catalog['packages'].items() if records)
            relative, record = next(iter(catalog['packages'][package].items()))
            inline = store.parent / package / 'templates' / relative
            inline.parent.mkdir(parents=True)
            inline.write_bytes((store / 'template_files' / record['source']).read_bytes())
            module = load(store / 'materialize.py')
            output = Path(directory) / 'workspace'
            with self.assertRaisesRegex(ValueError, 'inline and a shared copy'):
                module.expand_templates(package, output)
            self.assertFalse(output.exists())
            with self.assertRaisesRegex(ValueError, 'Path outside'):
                module.template_path(package, '../../outside.py')


if __name__ == '__main__':
    unittest.main()
