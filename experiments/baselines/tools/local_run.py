"""Prepare new local jobs using the frozen training implementations.

Preparation never trains a model. Checkpoint binding reads trusted locally produced
PyTorch checkpoints and verifies tensor/state identities before continuation.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shlex
import sys
import subprocess
from pathlib import Path
from local_recipes import job_recipe, native_recipe, plan_for, method_for, BASE_METHODS

REPO = Path(__file__).resolve().parents[3]
REL = Path('MD-MCIL/independent_runs/isbi_multiseed_20260928T034920Z')


def read(path):
    return json.loads(Path(path).read_text())


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(8 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def write_new(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x') as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write('\n')


def resolve_workspace(path):
    path = Path(path).resolve()
    if not (path / REL / 'scripts/runtime.py').is_file():
        raise ValueError('Materialize the baseline workspace first')
    return path


def validate_protocol(template, local, manifests):
    original, target = read(template), read(local)
    for key in ('schema_version', 'supervision_policy', 'sources', 'global_classes',
                'stages', 'source_sampling'):
        if original[key] != target[key]:
            raise ValueError('Scientific protocol changed: ' + key)
    expected = original['data_binding']['manifest_sha256']
    actual = target['data_binding']['manifest_sha256']
    if set(actual) != set(expected):
        raise ValueError('Local manifest set differs from the frozen protocol')
    for name, sha in actual.items():
        path = Path(manifests) / (name + '.parquet')
        if digest(path) != sha:
            raise ValueError('Local protocol/manifest hash mismatch: ' + name)
    for key in ('preprocessing_version', 'label_version'):
        if target['data_binding'].get(key) != original['data_binding'].get(key):
            raise ValueError('Data semantics changed: ' + key)
    return digest(local)


def configure_plan(plan, args, out):
    plan = copy.deepcopy(plan)
    validate_protocol(plan['protocol'], args.protocol, args.manifests)
    receipt = read(args.data_receipt)
    if receipt.get('status') != 'PREPARED' or receipt.get('no_resampling') is not True:
        raise ValueError('Training requires a PREPARED data receipt, including verified pixel caches')
    indexed = {(args.data_receipt.parent / row['path']).resolve(): row
               for row in receipt['manifests']}
    original = read(plan['protocol'])['data_binding']['manifest_sha256']
    for name, sha in read(args.protocol)['data_binding']['manifest_sha256'].items():
        path = (args.manifests / (name + '.parquet')).resolve()
        row = indexed.get(path, {})
        if (row.get('sha256') != sha or row.get('original_sha256') != original[name]
                or row.get('membership_order_masks_exclusions') != 'verified'):
            raise ValueError('Data receipt does not verify this frozen manifest: ' + name)
    plan['protocol'] = str(args.protocol.resolve())
    plan['run'].update(run_id=out.name, output_dir=str(out / 'runs'),
                       release_freeze=str(out / 'release_freeze.json'))
    plan['data'].update(manifest_dir=str(args.manifests.resolve()),
                        image_cache_dir=str(args.cache.resolve()),
                        volume_cache_dir=str(args.cache.resolve()))
    return plan


def stamp_job(job, plan, args, out):
    job = copy.deepcopy(job)
    for key in ('reference_run_id', 'reference_path', 'code_commit', 'historical_visible',
                'historical_gpu_name', 'status', 'priority', 'expected_t0_hash',
                't0_model_reference', 't0_reference_plan', 't0_source', 't0_source_plan',
                't0_state_source', 'dependencies', 'native_t0_adoption'):
        job.pop(key, None)
    job.update(run_id=out.name, plan=str(out / 'plan.json'),
               run_root=str(out / 'runs' / out.name), gpu=args.gpu,
               gpu_uuid=args.gpu_uuid, reproduction_mode='local')
    return job


def emit(job, plan, args, out, runtime='runtime.py'):
    if out.exists():
        raise ValueError('Output must be a new directory: ' + str(out))
    out.mkdir(parents=True)
    write_new(out / 'plan.json', plan)
    if job.get('_semantic_source_plan'):
        from t0_semantics import compare
        receipt = compare(job.pop('_semantic_source_plan'), out / 'plan.json')
        write_new(out / 't0_semantics.json', receipt)
        job['t0_semantics'] = str(out / 't0_semantics.json')
        job['t0_semantics_sha256'] = digest(out / 't0_semantics.json')
    if 'method_config' in job or '_inline_method' in job:
        method = method_for(job)
        write_new(out / 'method.json', method)
        job['method_config'] = str(out / 'method.json')
    job.pop('_inline_plan', None); job.pop('_inline_method', None)
    write_new(out / 'job.json', job)
    engine = args.workspace / REL / 'scripts' / runtime
    command = [sys.executable, str(engine), str(out / 'job.json')]
    write_new(out / 'preparation.json', {
        'status': 'PREPARED_NOT_EXECUTED', 'protocol_sha256': digest(args.protocol),
        'job_sha256': digest(out / 'job.json'), 'plan_sha256': digest(out / 'plan.json'),
        'data_receipt': str(args.data_receipt.resolve()), 'data_receipt_sha256': digest(args.data_receipt),
        'engine': str(engine), 'engine_sha256': digest(engine),
        'historical_result_identity': False,
    })
    prefix = f'CUDA_VISIBLE_DEVICES={args.gpu} '
    print(prefix + shlex.join(command + ['--prepare']))
    print(prefix + shlex.join(command))


def capture(args):
    out = args.output.resolve()
    config = args.workspace / REL / 'configs'
    # The original collection recipe has one identical fixed seed-allocation
    # rule for these seeds. Seed 2027 was originally supplied as an earlier run.
    source_seed = 2028 if args.seed == 2027 else args.seed
    template = config / f'isbi_T0_{args.family}_s{source_seed}_job.json'
    job = read(template)
    plan = read(job['plan'])
    if source_seed != args.seed:
        def reseed(value):
            if isinstance(value, dict):
                return {k: reseed(v) for k, v in value.items()}
            if isinstance(value, list):
                return [reseed(v) for v in value]
            if isinstance(value, int) and value == source_seed:
                return args.seed
            if isinstance(value, int) and source_seed * 10000 < value < source_seed * 10000 + 100:
                return args.seed * 10000 + value % 10000
            return value
        job, plan = reseed(job), reseed(plan)
    plan = configure_plan(plan, args, out)
    job = stamp_job(job, plan, args, out)
    job['source_template'] = str(template)
    emit(job, plan, args, out)


def native(args):
    original = native_recipe(args.workspace, args.method, args.seed, args.family)
    out = args.output.resolve()
    plan = configure_plan(plan_for(original), args, out)
    job = stamp_job(original, plan, args, out)
    job['kind'] = 'native_t0'
    job['expected_updates'] = [original['expected_updates'][0]]
    for key in ('state_mode', 'prior_state_mode', 't0_acquisition'):
        job.pop(key, None)
    if args.t0_identity:
        identity = verified_identity(args.t0_identity)
        if identity['seed'] != args.seed:
            raise ValueError('Native reference and shared T0 seeds differ')
        job.update(expected_t0_hash=identity['model_sha256'],
                   local_t0_identity=str(args.t0_identity.resolve()),
                   local_t0_identity_sha256=digest(args.t0_identity))
        job['_semantic_source_plan'] = identity['plan']
    else:
        job['local_reference_producer'] = True
    emit(job, plan, args, out)


def verified_identity(path):
    identity = read(path)
    if identity.get('status') != 'VERIFIED_LOCAL_T0':
        raise ValueError('Expected a T0 identity produced by the bind command')
    for file, sha in identity['files'].items():
        if digest(file) != sha:
            raise ValueError('Bound T0 asset changed: ' + file)
    return identity


def method(args):
    out = args.output.resolve()
    template = args.workspace / REL / 'configs' / (args.template + '_job.json')
    original = job_recipe(args.workspace, args.template)
    if original.get('kind') != 'cil' or original.get('source') != 'all':
        raise ValueError('This entry supports unified CIL jobs; Joint/S-full use their dedicated runtimes')
    identity = verified_identity(args.t0_identity) if args.t0_identity else None
    if identity is None and original['method'] not in ('rebll', 'rldam'):
        raise ValueError('This method requires a verified local shared T0')
    if identity is not None and identity['seed'] != original['seed']:
        raise ValueError('T0 and method training seeds differ')
    plan = configure_plan(plan_for(original), args, out)
    if identity is None:
        job = stamp_job(original, plan, args, out)
        emit(job, plan, args, out)
        return
    source_plan = read(identity['plan'])
    for key in ('model_config', 'optimizer', 'epochs_per_stage', 'batch_size',
                'base_data_order_seed', 'model_init_seed', 'head_init_seed',
                'warmup_ratio', 'min_lr_ratio', 'drop_last'):
        if source_plan['run'][key] != plan['run'][key]:
            raise ValueError('T0 training setting differs: ' + key)
    source_protocol, target_protocol = read(source_plan['protocol']), read(plan['protocol'])
    if source_protocol['stages'][0] != target_protocol['stages'][0]:
        raise ValueError('T0 stage definition differs')
    cross_protocol = any('_t0_' in name and target_protocol['data_binding']['manifest_sha256'].get(name) != sha
                         for name, sha in identity['manifest_sha256'].items())
    job = stamp_job(original, plan, args, out)
    job['expected_t0_hash'] = identity['model_sha256']
    job['local_t0_identity'] = str(args.t0_identity.resolve())
    job['local_t0_identity_sha256'] = digest(args.t0_identity)
    mode = original.get('state_mode')
    if mode == 'collected':
        adapter = method_for(original)['method']
        if adapter not in identity['collected_methods']:
            raise ValueError('Checkpoint lacks the real collected method state: ' + adapter)
    elif mode in ('same_method_complete', 'historical_online'):
        adapter = method_for(original)['method']
        if identity['method'] != adapter:
            raise ValueError('This job needs the full completed T0 of method ' + adapter)
    if original.get('t0_source'):
        job.update(t0_source=identity['checkpoint'], t0_source_plan=identity['plan'])
        if original.get('t0_state_source'):
            job['t0_state_source'] = identity['checkpoint']
        if original.get('native_t0_adoption'):
            job['native_t0_adoption'] = True
    else:
        # Preserve native T0 training where the paper used it. The resulting
        # model must still match the independently collected shared T0.
        job.update(t0_model_reference=identity['checkpoint'], t0_reference_plan=identity['plan'])
    if cross_protocol:
        job['_semantic_source_plan'] = identity['plan']
    if original.get('lambda_mas') is not None:
        job['expected_local_method_state_hash'] = identity['merged_state_sha256']
        job['expected_local_checkpoint_hash'] = identity['files'][identity['checkpoint']]
    emit(job, plan, args, out,
         'runtime_mas_v2.py' if original.get('lambda_mas') is not None else 'runtime.py')


def bind(args):
    """Read a trusted full checkpoint, never infer online state from a model."""
    job, plan = read(args.job), read(read(args.job)['plan'])
    checkpoint = args.checkpoint.resolve()
    if args.output.exists():
        raise ValueError('Identity already exists; refusing overwrite')
    sys.path.insert(0, str(Path(job['code']) / 'src'))
    workspace = resolve_workspace(args.workspace)
    sys.path.insert(0, str(workspace / REL / 'scripts'))
    from runtime import raw_checkpoint, merged_state
    from remcil.training.checkpoint import state_sha256
    raw = raw_checkpoint(checkpoint)
    state = merged_state(raw, checkpoint)
    for field, key in [('method_state', 'method_state_sha256'),
                       ('method_runtime_state', 'method_runtime_state_sha256')]:
        if raw.get(field) is not None and state_sha256(raw[field]) != raw.get(key):
            raise ValueError('Checkpoint state digest differs: ' + field)
    expected = job['expected_updates'][0]
    if raw.get('current_stage') != 'T0' or raw.get('epoch') != plan['run']['epochs_per_stage']:
        raise ValueError('Expected a complete fixed-budget T0 checkpoint')
    if raw.get('global_step') != expected or not raw.get('consolidation_complete'):
        raise ValueError('T0 update count or consolidation is incomplete')
    if not raw.get('optimizer_state_dict') or not raw.get('rng_state') or raw.get('scheduler_state') is None:
        raise ValueError('A model-only checkpoint cannot provide the required continuation state')
    methods = sorted((state or {}).get('collected_states', {}))
    if raw['method_name'] == 'isbi_t0_capture':
        if not state.get('complete') or state.get('steps') != expected:
            raise ValueError('Online collection did not finish the real T0 trajectory')
        if methods != sorted(job['capture_methods']):
            raise ValueError('Collected methods differ from the capture plan')
        si = state['collected_states'].get('si')
    else:
        si = state if raw['method_name'] == 'si' else None
    if si is not None and si.get('stats', {}).get('path_steps') != expected:
        raise ValueError('SI requires the true number of online path steps')
    protocol = read(plan['protocol'])
    if raw['data_manifest_sha256'] != protocol['data_binding']['manifest_sha256']:
        raise ValueError('T0 checkpoint and local protocol manifests differ')
    if raw['protocol_snapshot']['stages'][0] != protocol['stages'][0]:
        raise ValueError('T0 checkpoint and local protocol stage differ')
    files = {str(p.resolve()): digest(p) for p in
             [checkpoint, args.job, Path(job['plan']), Path(plan['protocol'])]}
    if raw.get('method_state_ref'):
        p = checkpoint.parent / raw['method_state_ref']['path']
        files[str(p.resolve())] = digest(p)
    write_new(args.output, {
        'status': 'VERIFIED_LOCAL_T0', 'checkpoint': str(checkpoint),
        'plan': str(Path(job['plan']).resolve()), 'seed': job['seed'],
        'family': job['family'], 'method': raw['method_name'],
        'model_sha256': raw['model_state_sha256'], 'merged_state_sha256': state_sha256(state),
        'static_state_sha256': raw.get('method_state_sha256'),
        'collected_methods': methods, 'updates': expected,
        'manifest_sha256': raw['data_manifest_sha256'], 'files': files,
        'historical_result_identity': False,
    })
    print(args.output.resolve())


def strength(args):
    """Bind the original low/high-strength runner to a completed local T0."""
    out = args.output.resolve()
    choices = []
    for rel in ['midl_validation/20261005T012001Z', 'midl_validation_round2/20261006T142459Z']:
        folder = args.workspace / rel
        choices.extend((folder, x) for x in read(folder / 'configs/c_matrix.json')
                       if x['name'] == args.name)
    if len(choices) != 1:
        raise ValueError('Choose one original strength job: ewc/si/lwf_low/high_s2027/2028/2029')
    folder, original = choices[0]
    original = copy.deepcopy(original)
    original.setdefault('seed', read(original['plan'])['run']['model_init_seed'])
    original.setdefault('point', original['name'].rsplit('_', 2)[1])
    identity = verified_identity(args.t0_identity)
    if identity['seed'] != original['seed'] or identity['method'] != original['method']:
        raise ValueError('Strength continuation needs the complete T0 of the same method and seed')
    if identity['updates'] != 9050 or not identity['static_state_sha256']:
        raise ValueError('Expected the completed 9050-update method T0 with static state')
    plan = configure_plan(read(original['plan']), args, out)
    reference = read(identity['plan'])
    for key in ('model_config', 'optimizer', 'epochs_per_stage', 'batch_size',
                'base_data_order_seed', 'model_init_seed', 'head_init_seed',
                'warmup_ratio', 'min_lr_ratio', 'drop_last'):
        if plan['run'][key] != reference['run'][key]:
            raise ValueError('Strength T0 configuration differs: ' + key)
    if read(plan['protocol']) != read(reference['protocol']):
        raise ValueError('Strength continuation must use the same verified local protocol')
    if out.exists():
        raise ValueError('Output must be a new directory')
    out.mkdir(parents=True)
    job = {k: original[k] for k in ('name', 'method', 'seed', 'strength', 'point')}
    job.update(plan=str(out / 'plan.json'), t0=identity['checkpoint'],
               expected_model_hash=identity['model_sha256'],
               expected_static_state_hash=identity['static_state_sha256'],
               expected_merged_state_hash=identity['merged_state_sha256'],
               test_enabled=False, gpu_uuid=args.gpu_uuid, physical_gpu=args.gpu,
               code=str(folder / 'code/formal'), engine=str(folder / 'scripts/c_runtime.py'),
               workspace=str(args.workspace), reproduction_mode='local',
               local_t0_identity=str(args.t0_identity.resolve()))
    write_new(out / 'plan.json', plan)
    write_new(out / 'job.json', job)
    write_new(out / 'preparation.json', {'status': 'PREPARED_NOT_EXECUTED',
               'input_identity_sha256': digest(args.t0_identity),
               'source_matrix_sha256': digest(folder / 'configs/c_matrix.json'),
               'new_updates': 18120, 'test_enabled': False})
    command = [sys.executable, str(REPO / 'experiments/baselines/tools/run_strength.py'),
               '--job', str(out / 'job.json')]
    prefix = 'CUDA_VISIBLE_DEVICES=' + args.gpu_uuid + ' '
    print(prefix + shlex.join(command + ['--freeze-only']))
    print(prefix + shlex.join(command + ['--train']))


def snapshot_code(args):
    """Commit only catalogued source files, never data or the whole workspace."""
    store = REPO / 'experiments/runtime'
    catalog = read(store / 'catalog.json')
    code = args.code.resolve()
    allowed = {str((args.workspace / mount).parent.parent.resolve()): (mount, version)
               for mount, version in catalog['mounts']['baselines'].items()
               if mount.endswith('/src/remcil')}
    if str(code) not in allowed:
        raise ValueError('Choose a materialized baseline code root listed in the runtime catalog')
    mount, version_name = allowed[str(code)]
    if (code / '.git').exists():
        status = subprocess.check_output(['git', '-C', str(code), 'status', '--porcelain'], text=True)
        if status:
            raise ValueError('Existing code snapshot is dirty; use a new materialized workspace')
        print(subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip())
        return
    version = catalog['versions'][version_name]
    paths = read(args.workspace / 'local_paths.json')
    files = []
    hashes = {}
    for relative in version['files']:
        source = store / version['overrides'].get(relative, 'base/remcil/' + relative)
        text = source.read_text()
        for key, value in paths.items():
            text = text.replace('@' + key + '@', value)
        target = args.workspace / mount / relative
        if target.read_bytes() != text.encode():
            raise ValueError('Materialized source differs from its declared version: ' + str(target))
        rel = str(target.relative_to(code)); files.append(rel); hashes[rel] = digest(target)
    # Ignore everything by default, and explicitly add only public source files.
    # Existing data, caches, credentials and training outputs are never staged.
    write_new(code / 'SOURCE_IDENTITY.json', {'runtime_version': version_name,
        'catalog_sha256': digest(store / 'catalog.json'), 'files': hashes})
    with (code / '.gitignore').open('x') as f:
        f.write('*\n!/.gitignore\n!/SOURCE_IDENTITY.json\n')
    subprocess.run(['git', 'init', '--quiet', str(code)], check=True)
    subprocess.run(['git', '-C', str(code), 'add', '-f', '--', '.gitignore', 'SOURCE_IDENTITY.json', *files], check=True)
    subprocess.run(['git', '-C', str(code), '-c', 'user.name=Local reproduction',
                    '-c', 'user.email=local-reproduction@localhost',
                    'commit', '--quiet', '-m', 'Freeze materialized scientific source'], check=True)
    print(subprocess.check_output(['git', '-C', str(code), 'rev-parse', 'HEAD'], text=True).strip())


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='command', required=True)
    for name in ('capture', 'method', 'strength', 'native'):
        p = subs.add_parser(name)
        p.add_argument('--workspace', type=Path, required=True)
        p.add_argument('--protocol', type=Path, required=True)
        p.add_argument('--data-receipt', type=Path, required=True)
        p.add_argument('--manifests', type=Path, required=True)
        p.add_argument('--cache', type=Path, required=True)
        p.add_argument('--output', type=Path, required=True)
        p.add_argument('--gpu', type=int, default=0)
        p.add_argument('--gpu-uuid', required=True)
        if name == 'capture':
            p.add_argument('--family', choices=['four', 'delayed', 'exposure', 'shared5'], default='four')
            p.add_argument('--seed', type=int, choices=[2027, 2028, 2029], required=True)
        elif name == 'native':
            p.add_argument('--method', choices=list(BASE_METHODS[:12]), required=True)
            p.add_argument('--seed', type=int, choices=[2027, 2028, 2029], required=True)
            p.add_argument('--family', choices=['four'], default='four')
            p.add_argument('--t0-identity', type=Path)
        elif name == 'method':
            p.add_argument('--template', required=True, help='Original job basename without _job.json')
            p.add_argument('--t0-identity', type=Path)
        else:
            p.add_argument('--name', required=True)
            p.add_argument('--t0-identity', type=Path, required=True)
    p = subs.add_parser('reference')
    for key in ('workspace', 'protocol', 'data-receipt', 'manifests', 'cache', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--kind', choices=['joint', 'sfull'], required=True)
    p.add_argument('--method', choices=['vanilla', 'mas', 'joint'], default='mas')
    p.add_argument('--source', choices=['native_2d', 'native_3d'])
    p.add_argument('--seed', type=int, choices=[2027, 2028, 2029], required=True)
    p.add_argument('--gpu', type=int, default=0); p.add_argument('--gpu-uuid', required=True)
    p.add_argument('--t0-only', action='store_true'); p.add_argument('--t0-identity', type=Path)
    p = subs.add_parser('bind-reference')
    p.add_argument('--config', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = subs.add_parser('matrix')
    for key in ('workspace', 'protocol', 'data-receipt', 'manifests', 'cache', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--gpu', type=int, default=0); p.add_argument('--gpu-uuid', required=True)
    p = subs.add_parser('execute-task')
    p.add_argument('--matrix', type=Path, required=True); p.add_argument('--task', required=True)
    p.add_argument('--phase', choices=['prepare', 'freeze', 'train', 'bind', 'all'], default='prepare')
    p = subs.add_parser('t0-semantics')
    p.add_argument('--source-plan', type=Path, required=True)
    p.add_argument('--target-plan', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p = subs.add_parser('snapshot-code')
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--code', type=Path, required=True)
    p = subs.add_parser('bind')
    p.add_argument('--workspace', type=Path, required=True)
    p.add_argument('--job', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == 'bind-reference':
        from local_references import bind as bind_reference
        if args.output.resolve().is_relative_to(REPO):
            parser.error('Keep private identities outside the repository')
        bind_reference(args); return
    if args.command == 'execute-task':
        from local_matrix import execute
        execute(args, REPO); return
    if args.command == 't0-semantics':
        from t0_semantics import compare
        if args.output.resolve().is_relative_to(REPO):
            parser.error('Keep private metadata receipts outside the repository')
        write_new(args.output, compare(args.source_plan, args.target_plan)); return
    args.workspace = resolve_workspace(args.workspace)
    if args.command == 'reference':
        from local_references import prepare as prepare_reference
        if args.output.resolve().is_relative_to(REPO):
            parser.error('Keep local runtime outputs outside the repository')
        prepare_reference(args, REPO); return
    if args.command == 'matrix':
        from local_matrix import build
        if args.output.resolve().is_relative_to(REPO):
            parser.error('Keep local runtime outputs outside the repository')
        build(args, REPO); return
    if args.command == 'snapshot-code':
        try:
            snapshot_code(args)
        except (ValueError, FileNotFoundError) as exc:
            parser.exit(1, str(exc) + '\n')
        return
    if args.output.resolve().is_relative_to(REPO):
        parser.error('Keep private runtime inputs and outputs outside the repository')
    try:
        {'capture': capture, 'method': method, 'bind': bind, 'strength': strength, 'native': native}[args.command](args)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        parser.exit(1, str(exc) + '\n')


if __name__ == '__main__':
    main()
