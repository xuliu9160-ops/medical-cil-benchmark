"""Prepare original Joint and separate-source references with local assets."""
from __future__ import annotations
import gzip
import importlib.util
import json
from pathlib import Path
import shlex
import subprocess
import sys
from local_recipes import REL, native_recipe, plan_for
from t0_semantics import TRAIN_KEYS


def prepare(args, repo):
    from local_run import configure_plan, read, write_new, digest
    out = args.output.resolve()
    if out.exists():
        raise ValueError('Reference output must be a new directory')
    original = native_recipe(args.workspace, 'mas', args.seed)
    plan = configure_plan(plan_for(original), args, out)
    code = args.workspace / 'MD-MCIL/code' / ('joint-references' if args.kind == 'joint' else 'unified-vs-separate-20260919')
    sys.path.insert(0, str(code / 'src'))
    out.mkdir(parents=True)
    write_new(out / 'plan.json', plan)
    from remcil.training.runner import RunPlan
    p = RunPlan.from_json(out / 'plan.json')
    provider = p.build_provider()
    provider.assert_formal_ready()
    job = {'kind': args.kind, 'seed': args.seed, 'gpu': args.gpu, 'gpu_uuid': args.gpu_uuid,
           'code': str(code), 'plan': str(out / 'plan.json'), 'run_id': out.name,
           'run_root': str(out / 'runs' / out.name), 'workspace': str(args.workspace),
           'config': str(out / 'reference.json'), 'reproduction_mode': 'local'}
    source_files = {str(args.protocol.resolve()): digest(args.protocol),
                    str(args.data_receipt.resolve()): digest(args.data_receipt)}
    source_files.update({str((args.manifests / (n + '.parquet')).resolve()): h
                        for n, h in read(args.protocol)['data_binding']['manifest_sha256'].items()})
    if args.kind == 'joint':
        from remcil.references.joint_data import joint_datasets
        _, datasets = joint_datasets(p)
        old_path = args.workspace / 'MD-MCIL/experiments/formal/formal_joint_four_stage_s2027_20260913_r1/resolved_config.json'
        config = read(old_path)
        config.update(run_id=out.name, run_root=job['run_root'], original_plan=job['plan'],
                      gpu=args.gpu, max_steps=config['matched_steps'], freeze=str(out / 'reference_freeze.json'),
                      union_manifest_sha256={s: ds.manifest_sha256 for s, ds in datasets.items()})
        config.pop('original_suite', None)
        config['initialization'] = f'scratch model/head seed {args.seed}, all classes from update zero'
        config['extension']['execution'] = 'disabled; original matched 27170-update endpoint only'
        job['expected_new_updates'] = 27170
        source_files[str(old_path)] = digest(old_path)
    else:
        if args.source not in ('native_2d', 'native_3d'):
            raise ValueError('S-full requires --source native_2d or native_3d')
        if args.t0_only and args.t0_identity:
            raise ValueError('A T0 producer cannot also inherit a completed T0')
        if args.method == 'joint' and (args.t0_only or args.t0_identity):
            raise ValueError('Separate-source Joint is initialized independently with its full head')
        if args.method == 'vanilla' and not args.t0_identity:
            raise ValueError('Separate-source FT must inherit the same-source MAS T0')
        scripts = args.workspace / REL / 'scripts'
        sys.path.insert(0, str(scripts))
        import sfull_engine as engine
        from remcil.references.joint_data import JointStream
        old_path = args.workspace / 'MD-MCIL/independent_runs/unified_vs_separate_20260919/runs' / f'uvs_four_{args.method}_{args.source}_20260919_r1/resolved_config.json'
        config = read(old_path)
        config.update(id=out.name, suite=str(out), plan=job['plan'], seed=args.seed,
                      run_root=job['run_root'], T0_only=args.t0_only, streams={},
                      isbi_job=str(out / 'job.json'), reproduction_mode='local',
                      initial_state_sha256=None,
                      initialization='frozen scratch configuration; actual initial tensors bound at first run')
        config.pop('initial_state_path', None)
        config.pop('T0_import', None); config.pop('T0_hash', None)
        if args.t0_identity:
            identity = verify_binding(args.t0_identity)
            if identity['seed'] != args.seed or identity['source'] != args.source or identity['method'] != 'mas':
                raise ValueError('Use a complete MAS T0 from the same seed and source')
            reference = read(identity['plan'])
            for key in TRAIN_KEYS:
                if plan['run'][key] != reference['run'][key]:
                    raise ValueError('S-full T0 training configuration differs: ' + key)
            if read(plan['protocol']) != read(reference['protocol']):
                raise ValueError('S-full continuation requires the same verified local protocol')
            config.update(T0_import=identity['checkpoint'], T0_hash=identity['model_sha256'],
                          local_t0_identity=str(args.t0_identity.resolve()))
            source_files[str(args.t0_identity.resolve())] = digest(args.t0_identity)
            source_files.update(identity['files'])
        stages = [p.spec.stage_names[-1]] if args.method == 'joint' else list(p.spec.stage_names)
        if args.t0_only:
            stages = stages[:1]
        joint_stream = None
        if args.method == 'joint':
            unions = {s: engine.source_dataset(provider, s, p.spec.stage_names[-1], True)
                      for s in p.spec.source_names}
            joint_stream = JointStream(p.spec, unions, p.config.batch_size, args.seed)
        for stage in stages:
            ds = engine.source_dataset(provider, args.source, stage, args.method == 'joint')
            if joint_stream is not None:
                steps = 27170; interval = 2717
                batches = [joint_stream.indices(i // joint_stream.steps_per_epoch)[args.source][i % joint_stream.steps_per_epoch]
                           for i in range(steps)]
            else:
                stage_index = p.spec.stage_index(stage)
                steps = 9050 if stage_index == 0 else 6040
                interval = steps // p.config.epochs_per_stage
                batches = []
                source_index = list(p.spec.source_names).index(args.source)
                for epoch in range(p.config.epochs_per_stage):
                    seed = engine.source_order_seed(engine.epoch_order_seed(args.seed, epoch), source_index, len(p.spec.source_names))
                    batches.extend(engine.cil_indices(len(ds), p.config.batch_size[args.source], interval, seed))
            stream = {'source': args.source, 'stage': stage, 'records_sha256': engine.record_digest(ds),
                      'samples': len(ds), 'total_steps': steps, 'save_interval': interval, 'batches': batches,
                      'generation': 'original source_dataset, cil_indices or JointStream; frozen local manifests'}
            path = out / 'streams' / (stage + '.json.gz'); path.parent.mkdir(exist_ok=True)
            with gzip.open(path, 'wt') as f:
                json.dump(stream, f)
            config['streams'][stage] = str(path); source_files[str(path)] = digest(path)
        job.update(source=args.source, method=args.method, expected_new_updates=(27170 if args.method == 'joint' else
                   9050 if args.t0_only else 18120 if args.t0_identity else 27170), engine=str(scripts / 'sfull_engine.py'))
        source_files[str(scripts / 'sfull_engine.py')] = digest(scripts / 'sfull_engine.py')
        source_files[str(scripts / 'runtime.py')] = digest(scripts / 'runtime.py')
        source_files[str(old_path)] = digest(old_path)
    write_new(out / 'reference.json', config); write_new(out / 'job.json', job)
    for path in (out / 'plan.json', out / 'reference.json', out / 'job.json'):
        source_files[str(path)] = digest(path)
    write_new(out / 'preparation.json', {'status': 'METADATA_PREPARED_NOT_TRAINED', 'files': source_files,
               'kind': args.kind, 'engine_numerics': 'original implementation', 'model_constructed': False})
    command = [sys.executable, str(repo / 'experiments/baselines/tools/run_reference.py'), '--job', str(out / 'job.json')]
    prefix = f'CUDA_VISIBLE_DEVICES={args.gpu} '
    print(prefix + shlex.join(command + ['--freeze-only']))
    print(prefix + shlex.join(command + ['--train']))


def verify_binding(path):
    from local_run import read, digest
    identity = read(path)
    if identity.get('status') != 'VERIFIED_LOCAL_SOURCE_T0':
        raise ValueError('Expected a bind-reference result')
    for file, sha in identity['files'].items():
        if digest(file) != sha:
            raise ValueError('Bound source T0 asset changed: ' + file)
    return identity


def bind(args):
    from local_run import read, digest, write_new
    config = read(args.config); job = read(config['isbi_job'])
    sys.path.insert(0, str(Path(job['code']) / 'src'))
    import torch
    from remcil.training.checkpoint import model_state_sha256, state_sha256
    checkpoint = args.checkpoint.resolve()
    raw = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if raw['stage'] != 'T0' or not raw['consolidated'] or raw['cursor'] != 9050:
        raise ValueError('Source T0 checkpoint must be complete at exactly 9050 updates')
    if raw['config_sha256'] != digest(args.config):
        raise ValueError('Source T0 checkpoint/config identity differs')
    if not raw.get('optimizer') or raw.get('scheduler') is None or not raw.get('rng'):
        raise ValueError('Source T0 requires full optimizer/scheduler/RNG state')
    if config['method'] != 'mas' or raw.get('method') is None:
        raise ValueError('Source T0 reference requires its real MAS state')
    files = {str(Path(p).resolve()): digest(p) for p in
             (checkpoint, args.config, config['plan'], read(config['plan'])['protocol'])}
    write_new(args.output, {'status': 'VERIFIED_LOCAL_SOURCE_T0', 'checkpoint': str(checkpoint),
        'plan': config['plan'], 'seed': config['seed'], 'source': config['source'], 'method': 'mas',
        'model_sha256': model_state_sha256(raw['model']), 'method_state_sha256': state_sha256(raw['method']),
        'updates': 9050, 'files': files})
    print(args.output.resolve())
