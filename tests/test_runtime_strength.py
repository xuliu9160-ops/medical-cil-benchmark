"""Fresh-process strength scratch paths, including the original write guards."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
_source_spec = importlib.util.spec_from_file_location('strength_template_sources', ROOT / 'experiments/runtime/materialize.py')
_sources = importlib.util.module_from_spec(_source_spec)
_source_spec.loader.exec_module(_sources)
COMMON = (
    'midl_validation/20261005T012001Z/scripts/common.py',
    'midl_validation_round2/20261006T142459Z/scripts/common.py',
)


@unittest.skipUnless(importlib.util.find_spec('torch'), 'requires the declared torch dependency')
class StrengthRuntimePathsTests(unittest.TestCase):
    def test_fresh_torch_and_temporary_files_remain_inside_both_guards(self):
        # Audit hooks cannot be removed. Each historical guard gets a new process,
        # as freeze and train do in the public entry point.
        program = r'''
import importlib.util, json, os, pathlib, sys, tempfile
repo, job, outside, common_path = map(pathlib.Path, sys.argv[1:])
sys.path.insert(0, str(repo / 'experiments/baselines/tools'))
from run_strength import configure_runtime_paths
tempfile.tempdir = str(outside)
configure_runtime_paths(job)
import torch
spec = importlib.util.spec_from_file_location('strength_common_test', common_path)
common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
common.R = job
common.guard_writes()
torch.use_deterministic_algorithms(True)
torch.optim.AdamW([torch.nn.Parameter(torch.zeros(1))])
with tempfile.NamedTemporaryFile() as file:
    assert pathlib.Path(file.name).resolve().is_relative_to(job)
    file.write(b'local scratch')
assert pathlib.Path(tempfile.gettempdir()).resolve().is_relative_to(job)
assert pathlib.Path(torch.hub.get_dir()).resolve().is_relative_to(job)
try:
    (outside / 'forbidden.txt').write_text('must remain blocked')
except PermissionError as error:
    assert 'write outside R denied' in str(error)
else:
    raise AssertionError('original write guard was bypassed')
print(json.dumps({'local_scratch': True, 'external_write_rejected': True}))
'''
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            outside = root / 'outside'; outside.mkdir()
            for index, relative in enumerate(COMMON):
                with self.subTest(runtime=relative):
                    job = root / f'job-{index}'; job.mkdir()
                    environment = dict(os.environ)
                    for variable in ('TMPDIR', 'TMP', 'TEMP', 'XDG_CACHE_HOME',
                                     'TORCH_HOME', 'TORCHINDUCTOR_CACHE_DIR',
                                     'TRITON_CACHE_DIR', 'CUDA_CACHE_PATH',
                                     'PYTORCH_KERNEL_CACHE_PATH', 'TORCH_COMPILE_DEBUG_DIR'):
                        environment[variable] = str(outside)
                    result = subprocess.run(
                        [sys.executable, '-c', program, str(ROOT), str(job), str(outside),
                         str(_sources.template_path('baselines', relative))],
                        text=True, capture_output=True, env=environment,
                    )
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertEqual(json.loads(result.stdout.strip().splitlines()[-1]),
                                     {'local_scratch': True, 'external_write_rejected': True})
                    self.assertFalse((outside / 'forbidden.txt').exists())


if __name__ == '__main__':
    unittest.main()
