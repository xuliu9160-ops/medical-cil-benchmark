#!/usr/bin/env python3
"""Run the original strength continuation with verified local inputs."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
from local_run import read, verified_identity, digest, write_new


def configure_runtime_paths(output):
    """Keep library scratch/cache writes inside the guarded job directory."""
    output = Path(output).resolve()
    runtime = output / '.runtime'
    paths = {
        'TMPDIR': runtime / 'tmp',
        'TMP': runtime / 'tmp',
        'TEMP': runtime / 'tmp',
        'XDG_CACHE_HOME': runtime / 'cache',
        'TORCH_HOME': runtime / 'cache/torch',
        'TORCHINDUCTOR_CACHE_DIR': runtime / 'cache/torchinductor',
        'TRITON_CACHE_DIR': runtime / 'cache/triton',
        'CUDA_CACHE_PATH': runtime / 'cache/cuda',
        'PYTORCH_KERNEL_CACHE_PATH': runtime / 'cache/torch-kernels',
        'TORCH_COMPILE_DEBUG_DIR': runtime / 'torch-compile-debug',
    }
    for path in set(paths.values()):
        if not path.resolve().is_relative_to(output):
            raise ValueError('Runtime scratch/cache path escapes the job directory')
        path.mkdir(parents=True, exist_ok=True)
    os.environ.update({name: str(path) for name, path in paths.items()})
    # tempfile may have cached the system directory before this entry point ran.
    tempfile.tempdir = str(paths['TMPDIR'])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--freeze-only', action='store_true')
    group.add_argument('--train', action='store_true')
    args = p.parse_args()
    job = read(args.job); identity = verified_identity(job['local_t0_identity'])
    if job['expected_model_hash'] != identity['model_sha256'] or job['t0'] != identity['checkpoint']:
        raise ValueError('Job differs from its verified T0 binding')
    out = args.job.resolve().parent
    if os.environ.get('CUDA_VISIBLE_DEVICES') != job['gpu_uuid']:
        raise ValueError('Set CUDA_VISIBLE_DEVICES to the recorded GPU UUID')
    # Configure before importing the engine/PyTorch, in both fresh-process phases.
    # The training write guard remains unchanged and covers these directories.
    configure_runtime_paths(out)
    sys.path.insert(0, str(Path(job['code']) / 'src'))
    sys.path.insert(0, str(Path(job['engine']).parent))
    import common
    common.R = out; common.P = Path(job['workspace']) / 'MD-MCIL'
    common.UUID = job['gpu_uuid']; common.GPU_INDEX = job['physical_gpu']
    (out / 'logs').mkdir(exist_ok=True)
    spec = importlib.util.spec_from_file_location('local_strength_engine', job['engine'])
    engine = importlib.util.module_from_spec(spec); spec.loader.exec_module(engine)
    import torch
    torch.set_num_threads(1)
    plan = read(job['plan']); freeze = Path(plan['run']['release_freeze'])
    if args.freeze_only:
        if freeze.exists():
            raise FileExistsError('Local release freeze already exists')
        runner = engine.Runner(job)
        runner.provider.assert_formal_ready()
        identity_now = engine.run_identity(runner.spec, runner.config, runner.method, runner._data_config)
        if identity_now['git']['dirty'] or not identity_now['git']['commit']:
            raise ValueError('Commit the materialized code snapshot before freezing')
        engine.prepare(job)
        write_new(out / 'local_acceptance.json', {
            'status': 'INPUTS_VERIFIED_GPU_EXECUTION_NOT_TESTED',
            'job_sha256': digest(args.job), 'plan_sha256': digest(job['plan']),
            't0_identity_sha256': digest(job['local_t0_identity']),
            'engine_sha256': digest(job['engine']), 'test_enabled': False,
        })
    else:
        acceptance = read(out / 'local_acceptance.json')
        for key, path in [('job_sha256', args.job), ('plan_sha256', job['plan']),
                          ('t0_identity_sha256', job['local_t0_identity']), ('engine_sha256', job['engine'])]:
            if acceptance[key] != digest(path):
                raise ValueError('Prepared input changed: ' + key)
        lease = common.gpu_lease()
        try:
            common.guard_writes()
            runner = engine.Runner(job); result = runner.run()
            if [x.optimizer_steps for x in result.stages] != [9050, 6040, 6040, 6040]:
                raise RuntimeError('Fixed update budget differs')
            if result.stages[0].optimizer_steps_this_process != 0:
                raise RuntimeError('Continuation unexpectedly trained T0')
            common.write(out / 'completion.json', {'status': 'COMPLETED',
                'new_updates': 18120, 'inherited_updates': 9050, 'test_evaluated': False})
        finally:
            lease.close()


if __name__ == '__main__':
    main()
