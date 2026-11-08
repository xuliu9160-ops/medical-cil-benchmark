"""The complete three-seed 14/20-candidate dependency graph."""
from __future__ import annotations
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from local_recipes import BASE_METHODS, job_recipe, REL


def build(args, repo):
    output = args.output.resolve()
    if output.exists():
        raise ValueError('Matrix output must be a new directory')
    output.mkdir(parents=True)
    cli = str(repo / 'scripts/prepare_run.py')
    shared = ['--workspace', str(args.workspace), '--protocol', str(args.protocol.resolve()),
              '--data-receipt', str(args.data_receipt.resolve()), '--manifests', str(args.manifests.resolve()),
              '--cache', str(args.cache.resolve()), '--gpu', str(args.gpu), '--gpu-uuid', args.gpu_uuid]
    membership = {}
    with (repo / 'results/selection/candidates.csv').open() as f:
        for row in csv.DictReader(f):
            if row['config_key'] in BASE_METHODS or row['config_key'].split('_')[0] in ('ewc', 'si', 'lwf'):
                if 'Pool 20' in row['candidate_sets']:
                    membership[row['config_key']] = [x.strip() for x in row['candidate_sets'].split('|')]
    tasks, runs = [], []
    def add(name, kind, options, dependencies=()):
        folder = output / 'jobs' / name
        task = {'id': name, 'kind': kind, 'output': str(folder), 'dependencies': list(dependencies),
                'prepare_command': [sys.executable, cli, kind, *shared, *options, '--output', str(folder)],
                'identity': str(folder / 'identity.json')}
        tasks.append(task)
        return task
    for seed in (2027, 2028, 2029):
        capture = add(f'capture_s{seed}', 'capture', ['--seed', str(seed), '--family', 'four'])
        ewc = None
        if seed == 2027:
            ewc = add('native_ewc_s2027', 'native', ['--method', 'ewc', '--seed', '2027',
                      '--t0-identity', capture['identity']], [capture['id']])
        baseline = {}
        for key in BASE_METHODS:
            template = f'isbi_four_U_{key}_all_s{seed}'
            original = job_recipe(args.workspace, template)
            if key.startswith('mas_lambda_'):
                parent = baseline['mas']
            elif key == 'ewc' and seed == 2027:
                parent = ewc
            else:
                parent = capture
            options = ['--template', template]
            dependencies = []
            if key not in ('rebll', 'rldam'):
                options += ['--t0-identity', parent['identity']]
                dependencies = [parent['id']]
            task = add(f'{key}_s{seed}', 'method', options, dependencies)
            baseline[key] = task
            run_root = Path(task['output']) / 'runs' / Path(task['output']).name
            runs.append({'run_id': task['id'], 'config_key': key, 'seed': seed,
                'condition': 'ordinary4', 'candidate_sets': membership[key],
                'run_root': str(run_root), 'plan': str(Path(task['output']) / 'plan.json'),
                'code': original['code'], 'predictions_dir': str(run_root / 'predictions'),
                'dev_predictions': {f'T{i}': str(run_root / 'predictions' / f'dev_T{i}.parquet') for i in range(4)},
                'preparation_task': task['id']})
        for method in ('ewc', 'si', 'lwf'):
            for point in ('low', 'high'):
                key = method + '_' + point
                task = add(f'{key}_s{seed}', 'strength', ['--name', f'{key}_s{seed}',
                           '--t0-identity', baseline[method]['identity']], [baseline[method]['id']])
                folder = ('midl_validation/20261005T012001Z' if seed == 2027 else
                          'midl_validation_round2/20261006T142459Z')
                run_root = Path(task['output']) / 'runs' / Path(task['output']).name
                runs.append({'run_id': task['id'], 'config_key': key, 'seed': seed,
                    'condition': 'ordinary4', 'candidate_sets': membership[key],
                    'run_root': str(run_root), 'plan': str(Path(task['output']) / 'plan.json'),
                    'code': str(args.workspace / folder / 'code/formal'),
                    'predictions_dir': str(run_root / 'predictions'),
                    'dev_predictions': {f'T{i}': str(run_root / 'predictions' / f'dev_T{i}.parquet') for i in range(4)},
                    'preparation_task': task['id']})
    conditions = {}
    for run in runs:
        run.update(code_path=str(Path(run['code']) / 'src'), run_directory=run['run_root'],
                   evaluation_directory=run['predictions_dir'])
        for name in run['candidate_sets']:
            conditions.setdefault(name, set()).add(run['config_key'])
    result = {'schema_version': 1, 'partition': 'internal_development',
              'conditions': [{'name': name, 'config_keys': sorted(keys),
                              'seeds': [2027, 2028, 2029], 'epsilon': .02}
                             for name, keys in sorted(conditions.items())], 'status': 'PLANNED_NOT_EXECUTED', 'workspace': str(args.workspace),
              'runs': runs, 'tasks': tasks, 'scope': 'Pool 14/20, three seeds; no training is started'}
    (output / 'runs.json').write_text(json.dumps(result, indent=2) + '\n')
    print(output / 'runs.json')
    return result


def execute(args, repo):
    from local_run import read, verified_identity
    matrix = read(args.matrix)
    jobs = {task['id']: task for task in matrix['tasks']}
    if args.task not in jobs:
        raise ValueError('Unknown matrix task: ' + args.task)
    task = jobs[args.task]
    phases = ('prepare', 'freeze', 'train', 'bind') if args.phase == 'all' else (args.phase,)
    for phase in phases:
        for dependency in task['dependencies']:
            verified_identity(jobs[dependency]['identity'])
        folder = Path(task['output'])
        if phase == 'prepare':
            subprocess.run(task['prepare_command'], check=True)
            continue
        job = read(folder / 'job.json')
        workspace = Path(matrix['workspace'])
        if phase == 'freeze':
            subprocess.run([sys.executable, str(repo / 'scripts/prepare_run.py'), 'snapshot-code',
                            '--workspace', str(workspace), '--code', job['code']], check=True)
        if phase in ('freeze', 'train'):
            environment = dict(os.environ)
            if task['kind'] == 'strength':
                environment['CUDA_VISIBLE_DEVICES'] = job['gpu_uuid']
                command = [sys.executable, str(repo / 'experiments/baselines/tools/run_strength.py'),
                           '--job', str(folder / 'job.json'), '--freeze-only' if phase == 'freeze' else '--train']
            else:
                environment['CUDA_VISIBLE_DEVICES'] = str(job['gpu'])
                engine = 'runtime_mas_v2.py' if job.get('lambda_mas') is not None else 'runtime.py'
                command = [sys.executable, str(workspace / REL / 'scripts' / engine), str(folder / 'job.json')]
                if phase == 'freeze':
                    command.append('--prepare')
            subprocess.run(command, env=environment, check=True)
        elif phase == 'bind':
            if task['kind'] == 'strength':
                continue  # These candidates have no downstream initialization consumer.
            checkpoint = folder / 'runs' / folder.name / 'checkpoints/complete_T0.pt'
            subprocess.run([sys.executable, str(repo / 'scripts/prepare_run.py'), 'bind',
                            '--workspace', str(workspace), '--job', str(folder / 'job.json'),
                            '--checkpoint', str(checkpoint), '--output', task['identity']], check=True)
