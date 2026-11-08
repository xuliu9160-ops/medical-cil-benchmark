"""Publish validation trajectories from their actual checkpoints and dev reports.

No evaluation or training is performed here. Missing scientific records are an
error; only the inherited T0 report can be recovered from its verified source.
"""
import copy
import torch
from common import read, write, sha, N
from remcil.training.checkpoint import model_state_sha256


def require(value, message):
    if not value:
        raise ValueError(message)


def checkpoint_record(runner, root, stage, kind, identity=None):
    """Check saved tensors without constructing a second full-size model."""
    name = 'canonical' if kind == 'canonical' else 'complete'
    path = root / f'checkpoints/{name}_{stage}.pt'
    payload = torch.load(path, map_location='cpu', weights_only=False, mmap=True)
    require(payload['kind'] == kind and payload['current_stage'] == stage,
            f'Wrong checkpoint kind/stage: {path}')
    require(payload['protocol_snapshot'] == runner.spec.to_dict(),
            f'Checkpoint protocol differs: {path}')
    require(payload['model_init_seed'] == runner.config.model_init_seed and
            payload['head_init_seed'] == runner.config.head_init_seed,
            f'Checkpoint seed differs: {path}')
    require(payload['model_state_sha256'] == model_state_sha256(payload['model_state_dict']),
            f'Checkpoint tensor digest differs: {path}')
    if identity is not None:
        require(payload['run_provenance'] == identity, f'Checkpoint provenance differs: {path}')
    record = {key: payload[key] for key in ('kind', 'current_stage', 'model_state_sha256',
              'architecture_sha256', 'run_provenance', 'epoch', 'global_step', 'consolidation_complete')}
    record.update(path=str(path), file_sha256=sha(path))
    return record


def _same_or_write(path, value):
    if path.exists():
        require(read(path) == value, f'Existing artifact differs: {path}')
    else:
        write(path, value)


def inherit_t0_report(runner, source):
    """Bind the source's real dev report to the imported local canonical T0."""
    root = runner.layout.root
    source_identity = read(source / 'provenance.json')
    require(source_identity['run_id'] == runner.raw['_midl']['t0_id'] and
            source_identity['seed'] == runner.config.model_init_seed and
            source_identity['freeze_sha256'] == sha(N / 'freeze.json'),
            'Inherited T0 source identity differs')
    complete = checkpoint_record(runner, source, 'T0', 'resume', source_identity)
    canonical = checkpoint_record(runner, root, 'T0', 'canonical', runner._identity)
    require(complete['consolidation_complete'] and
            complete['model_state_sha256'] == canonical['model_state_sha256'],
            'Inherited T0 checkpoint differs from its source')
    require(read(source / 'dev_complete.json')['freeze_sha256'] == sha(N / 'freeze.json'),
            'Inherited T0 source completion has a different freeze')
    require(read(source / 'evidence/T0_complete.json')['complete_sha256'] == complete['file_sha256'],
            'Inherited T0 source completion digest differs')
    source_report = source / 'reports/stage_T0.json'
    report = read(source_report)
    require(report['stage'] == 'T0' and report['dev_evaluation'] is not None and
            report['canonical_model_state_sha256'] == canonical['model_state_sha256'] and
            report['optimizer_steps'] == complete['global_step'] and report['epochs'] == complete['epoch'],
            'Inherited T0 source report disagrees with its checkpoint')
    files = {str(source_report): sha(source_report),
             str(source / 'provenance.json'): sha(source / 'provenance.json')}
    for relative in ('predictions/dev_T0.parquet', 'metrics/dev_T0_summary.json',
                     'metrics/dev_T0_per_class.json'):
        original, destination = source / relative, root / relative
        digest = sha(original)
        if destination.exists():
            require(sha(destination) == digest, f'Inherited T0 dev artifact differs: {destination}')
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(original.read_bytes())
        files[str(original)] = digest
    require(read(root / 'metrics/dev_T0_summary.json') == report['dev_evaluation'],
            'Inherited T0 summary differs from the source stage report')
    inherited = {'source_run_id': source_identity['run_id'], 'source_run_directory': str(source),
                 'source_provenance': source_identity, 'source_complete': complete,
                 'source_files': files, 'new_optimizer_steps': 0, 'new_omega_estimates': 0}
    report = copy.deepcopy(report)
    report.update(canonical_checkpoint=canonical['path'], source_model_state_sha256=canonical['model_state_sha256'],
                  start_epoch=complete['epoch'], epochs_run=0, optimizer_steps_this_process=0,
                  epochs_detail=[], inherited_stage=inherited)
    _same_or_write(root / 'reports/stage_T0.json', report)
    return report


def publish_manifest(runner):
    """Reconcile completed records, including a previously completed worker run."""
    runner._admit()
    root = runner.layout.root
    stages = ['T0'] if runner.raw['_midl']['t0_only'] else list(runner.spec.stage_names)
    if not runner.raw['_midl']['t0_only']:
        inherit_t0_report(runner, N / 'outputs' / runner.raw['_midl']['t0_id'])
    reports, anchors, files, architecture = [], {}, {}, None
    for stage in stages:
        report_path = runner.layout.stage_report(stage)
        report = read(report_path)
        canonical = checkpoint_record(runner, root, stage, 'canonical', runner._identity)
        require(report['stage'] == stage and report['canonical_model_state_sha256'] == canonical['model_state_sha256'] and
                report['canonical_checkpoint'] == canonical['path'], f'Stage report identity differs: {stage}')
        require(report['dev_evaluation'] and report['dev_evaluation']['stage'] == stage and
                report['dev_evaluation'] == read(root / f'metrics/dev_{stage}_summary.json'),
                f'Missing or inconsistent original development report: {stage}')
        completion = read(root / f'evidence/{stage}_complete.json') if stage != 'T0' or runner.raw['_midl']['t0_only'] else None
        complete = checkpoint_record(runner, root, stage, 'resume', runner._identity)
        require(complete['consolidation_complete'] and complete['model_state_sha256'] == canonical['model_state_sha256'] and
                complete['global_step'] == report['optimizer_steps'] and complete['epoch'] == report['epochs'],
                f'Completed stage budget/model differs from its report: {stage}')
        if completion is not None:
            require(completion['complete_sha256'] == complete['file_sha256'], f'Completed stage file differs: {stage}')
        if architecture is not None:
            require(architecture == canonical['architecture_sha256'], 'Stage architectures differ')
        architecture = canonical['architecture_sha256']
        anchors[stage] = canonical['model_state_sha256']
        reports.append(report)
        for path in (report_path, root / f'predictions/dev_{stage}.parquet',
                     root / f'metrics/dev_{stage}_summary.json', root / f'metrics/dev_{stage}_per_class.json'):
            files[str(path.relative_to(root))] = sha(path)
        files[f'checkpoints/canonical_{stage}.pt'] = canonical['file_sha256']
        files[f'checkpoints/complete_{stage}.pt'] = complete['file_sha256']
    result = {'run_id': runner.run_id, 'protocol_id': runner.spec.protocol_id,
              'protocol_sha256': runner.spec.protocol_sha256, 'config_sha256': runner.config.config_sha256,
              'architecture_sha256': architecture, 'method_name': runner.method.name,
              'config': runner.config.to_dict(), 'protocol_snapshot': runner.spec.to_dict(),
              'run_tier': runner.config.run_tier, 'run_provenance': runner._identity,
              'stages': reports, 'stage_anchors': anchors, 'dev_artifact_sha256': files,
              'data_provider': runner.provider.describe(), 'method': runner.method.describe(),
              'trajectory_complete': stages == list(runner.spec.stage_names),
              'optimizer_steps_represented': sum(row['optimizer_steps'] for row in reports),
              'optimizer_steps_excluding_inherited': sum(row['optimizer_steps'] for row in reports if not row.get('inherited_stage')),
              'scope': 'Actual completed stage reports and canonical checkpoints; inherited T0 adds no new training or Omega estimation'}
    # Provider counters vary between resume processes; publish only once and
    # validate the immutable scientific records when a manifest already exists.
    path = runner.layout.manifest
    if path.exists():
        old = read(path)
        for key in result.keys() - {'data_provider', 'method'}:
            require(old.get(key) == result[key], f'Completed manifest differs: {key}')
    else:
        write(path, result)
    return result
