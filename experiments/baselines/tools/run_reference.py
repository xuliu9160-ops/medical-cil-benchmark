#!/usr/bin/env python3
"""Execute a locally frozen original Joint/S-full reference."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
from local_run import read, digest, write_new, REPO, REL


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--job', type=Path, required=True)
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument('--freeze-only', action='store_true'); g.add_argument('--train', action='store_true')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args(); job = read(args.job); out = args.job.resolve().parent
    preparation = read(out / 'preparation.json')
    for file, sha in preparation['files'].items():
        if digest(file) != sha:
            raise ValueError('Reference preparation input changed: ' + file)
    if args.freeze_only:
        subprocess.run([sys.executable, str(REPO / 'scripts/prepare_run.py'), 'snapshot-code',
                        '--workspace', job['workspace'], '--code', job['code']], check=True)
        commit = subprocess.check_output(['git', '-C', job['code'], 'rev-parse', 'HEAD'], text=True).strip()
        freeze = {'git_commit': commit, 'code_root': job['code'],
                  'files': {**preparation['files'], str(Path(__file__).resolve()): digest(__file__)},
                  'scope': 'local scientific inputs and code; no inherited technical acceptance'}
        name = 'reference_freeze.json' if job['kind'] == 'joint' else 'S_FULL_FREEZE.json'
        write_new(out / name, freeze)
        return
    name = 'reference_freeze.json' if job['kind'] == 'joint' else 'S_FULL_FREEZE.json'
    frozen = read(out / name)
    if subprocess.check_output(['git', '-C', job['code'], 'rev-parse', 'HEAD'], text=True).strip() != frozen['git_commit']:
        raise ValueError('Reference scientific source commit changed')
    if subprocess.check_output(['git', '-C', job['code'], 'status', '--porcelain'], text=True):
        raise ValueError('Reference scientific source changed')
    for file, sha in frozen['files'].items():
        if digest(file) != sha:
            raise ValueError('Frozen reference input changed: ' + file)
    sys.path.insert(0, str(Path(job['code']) / 'src'))
    sys.path.insert(0, str(Path(job['workspace']) / REL / 'scripts'))
    from runtime import gpu_check
    gpu_check(job)
    if job['kind'] == 'joint':
        from remcil.references import joint
        joint.extension_decision = lambda curve, threshold: False
        joint.JointRunner(job['config']).run(resume=args.resume)
        status = read(Path(job['run_root']) / 'status.json')
        if status['status'] != 'COMPLETED' or status['total_updates'] != 27170:
            raise RuntimeError('Joint fixed-budget completion differs')
    else:
        import sfull_engine
        sfull_engine.run(job['config'], resume=args.resume)
        status = read(Path(job['run_root']) / 'status.json')
        if status['status'] != 'COMPLETED' or status['totals']['updates'] != job['expected_new_updates']:
            raise RuntimeError('S-full fixed-budget completion differs')


if __name__ == '__main__':
    main()
