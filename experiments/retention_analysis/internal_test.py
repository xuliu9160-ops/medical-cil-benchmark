"""Held-out internal readout of development-locked choices.

The selection lock is verified before the first test manifest is opened. This
module never calls a selection rule and never changes training plans. Each model
is evaluated by its own restored runtime, including the runtime's original
manifest provider, masking, prediction writer and stage report implementation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

from internal import (ROOT, SOURCES, load_stage, metrics, read, require, resolve,
                      sha, stage_definition, verify_stage_report, write)

sys.path.insert(0, str(ROOT / 'experiments/external_evaluation'))
from inference import runtime_fingerprint, runtime_modules


def canonical_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                    ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def fresh_output(path):
    path = Path(path).resolve()
    require(not path.exists() and not path.is_relative_to(ROOT),
            'Use a new private output directory outside the repository')
    return path


def load_lock(selection_path):
    """Recheck the complete development lock, without opening test inputs."""
    selection_path = Path(selection_path).resolve()
    selection_digest = sha(selection_path)
    selection = read(selection_path)
    require(selection.get('schema_version') == 1 and selection.get('partition') == 'internal_development',
            'An internal-development selection lock is required')
    catalog_path = selection_path.parent / 'internal_test_catalog.json'
    identity_path = selection_path.parent / 'input_identity.json'
    require(sha(catalog_path) == selection['internal_test_catalog_sha256'], 'Internal test catalog changed after selection')
    require(sha(identity_path) == selection['input_identity_sha256'], 'Development input identity lock changed')
    catalog, identity = read(catalog_path), read(identity_path)
    require(catalog.get('schema_version') == 1 and catalog.get('partition') == 'internal_development', 'Invalid internal test catalog')
    candidates = {row['run_id']: row for row in catalog['candidates']}
    require(len(candidates) == len(catalog['candidates']) and set(candidates) == set(identity), 'Candidate/input identity coverage differs')
    assets = {row['run_id']: row for row in catalog['runs']}
    require(len(assets) == len(catalog['runs']), 'Duplicate selected run')
    expected = {(c['name'], seed, rule) for c in selection['conditions'] for seed in c['seeds'] for rule in ('A', 'C')}
    decisions = selection['decisions']
    actual = {(row['condition'], row['seed'], row['rule']) for row in decisions}
    require(len(actual) == len(decisions) and actual == expected, 'Incomplete or duplicate frozen decisions')
    selected = set()
    for decision in decisions:
        if decision['status'] != 'SELECTED':
            require(decision.get('run_id') is None and decision.get('config_key') is None,
                    'An unselected decision must not substitute a model')
            continue
        run_id = decision['run_id']
        require(run_id in candidates, 'Selected run absent from frozen candidates')
        row = candidates[run_id]
        require(row['seed'] == decision['seed'] and row['config_key'] == decision['config_key']
                and decision['condition'] in row['candidate_sets'], 'Frozen decision/run membership mismatch')
        selected.add(run_id)
    require(set(assets) == selected, 'Internal catalog must contain all and only the locked A/C selections')
    checked, code_hashes = {}, {}
    for run_id, row in candidates.items():
        for value, expected_sha in identity[run_id].items():
            path = Path(value)
            require(path.is_absolute(), 'Development input paths must be absolute')
            if value not in checked:
                checked[value] = sha(path)
            require(checked[value] == expected_sha, 'Development input changed after selection: ' + value)
        for key in ('plan', 'protocol'):
            path = Path(row[key]['path'])
            require(path.is_absolute() and sha(path) == row[key]['sha256'], key + ' changed after selection')
        plan = read(row['plan']['path'])
        require(plan['run']['run_id'] == run_id and plan['run']['model_init_seed'] == row['seed']
                and plan['run']['head_init_seed'] == row['seed'], 'Frozen plan/run seed identity mismatch')
        require(resolve(Path(row['plan']['path']).parent, plan['protocol']) == Path(row['protocol']['path']),
                'Frozen plan points at another protocol')
        require(canonical_hash(plan['data']) == row['data_config_sha256'], 'Frozen data configuration changed')
        code = row['runtime']['code_path']
        if code not in code_hashes:
            code_hashes[code] = runtime_fingerprint(Path(code))
        require(code_hashes[code] == row['runtime']['code_sha256'], 'Runtime changed after development selection')
        if run_id not in assets:
            continue
        asset = assets[run_id]
        for key in ('plan', 'protocol', 'runtime', 'data_config_sha256', 'seed', 'run_directory'):
            require(asset[key] == row[key], 'Selected asset differs from frozen candidate: ' + key)
        protocol = read(asset['protocol']['path'])
        _, stages, anchors = stage_definition(protocol)
        require([st['stage'] for st in asset['stages']] == stages and asset['anchors'] == anchors,
                'Selected checkpoint stages/anchors differ from protocol')
        for stage in asset['stages']:
            require(sha(stage['checkpoint']) == stage['checkpoint_sha256'], 'Selected checkpoint changed after development selection')
    require(sha(selection_path) == selection_digest, 'Selection lock changed while verifying it')
    return selection, assets, dict(selection_sha256=selection_digest,
                                  internal_test_catalog_sha256=selection['internal_test_catalog_sha256'],
                                  input_identity_sha256=selection['input_identity_sha256'])


def checkpoint_identity(loaded, asset, stage, plan):
    require(loaded.model_state_sha256 == stage['model_state_sha256'], 'Checkpoint tensor identity differs from selected development model')
    require(loaded.model_init_seed == loaded.head_init_seed == asset['seed'], 'Checkpoint seed differs from selected run')
    require(loaded.protocol_sha256 == plan.spec.protocol_sha256, 'Checkpoint protocol differs from selected run')
    provenance = loaded.run_provenance
    require(isinstance(provenance, dict) and provenance.get('run_id') == asset['run_id'], 'Checkpoint run provenance differs from selected run')
    # Standard baselines record the complete training identity; the validation
    # worker records its own immutable freeze/config identity. Verify every
    # standard field when present without inventing a formal-training identity.
    for key, expected in (('protocol_sha256', plan.spec.protocol_sha256),
                          ('common_config_sha256', plan.config.config_sha256),
                          ('data_config', plan.data), ('seed', asset['seed']),
                          ('config_sha256', asset['plan']['sha256'])):
        if key in provenance:
            require(provenance[key] == expected, 'Checkpoint training provenance differs: ' + key)
    return provenance


def infer(selection_path, output, *, device='cpu'):
    output = fresh_output(output)
    selection, assets, lock = load_lock(selection_path)
    # These imports and all test access follow verification of the dev-only lock.
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    import torch
    parsed = torch.device(device)
    require(parsed.type in ('cpu', 'cuda'), 'Use CPU or an explicit CUDA device for held-out evaluation')
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    # Validation's original runtime disables the MHA fast path as well.
    torch.backends.mha.set_fastpath_enabled(False)
    output.mkdir(parents=True)
    index = dict(schema_version=1, partition='internal_test', **lock, runs={},
                 selection_recomputed=False, training_performed=False,
                 evaluation=dict(device=device, dtype='float32', torch=torch.__version__, numpy=np.__version__),
                 authorization='verified development selection lock before test access')
    for ordinal, (run_id, asset) in enumerate(assets.items()):
        folder = output / f'run_{ordinal:03d}'
        folder.mkdir()
        code = Path(asset['runtime']['code_path'])
        with runtime_modules(code) as (checkpoint, _):
            from remcil.training.runner import RunPlan
            from remcil.evaluation.predictions import collect_stage_predictions
            from remcil.evaluation.artifacts import save_predictions
            from remcil.evaluation.stage_report import evaluate_stage
            raw_plan = read(asset['plan']['path'])
            # Method hyperparameters are worker metadata, not RunPlan settings.
            # Preserve all other fields; the original parser still rejects typos.
            raw_plan.pop('method', None)
            plan = RunPlan.from_dict(raw_plan, base_dir=str(Path(asset['plan']['path']).parent))
            require(plan.data.get('provider') == 'manifest', 'Internal test readout requires the bound manifest provider')
            require(plan.data.get('limit_rows') is None and not plan.data.get('allow_missing_volumes', False),
                    'No truncated or placeholder test readout')
            require(not plan.data.get('runtime_paths', {}).get('overlay'), 'Training smoke overlays cannot authorize test readout')
            provider = plan.build_provider()
            # The original validation provider has a sealed-group test gate.
            # This workflow's equivalent authorization is the verified full
            # development lock above; no code or guard is replaced.
            provider.midl_test_authorized = True
            manifests = resolve(Path(asset['plan']['path']).parent, plan.data['manifest_dir'])
            protocol = read(asset['protocol']['path'])
            cohort = plan.data.get('test_cohort', 'silver')
            result = dict(run_id=run_id, seed=asset['seed'], protocol_sha256=asset['protocol']['sha256'],
                          code_sha256=asset['runtime']['code_sha256'], plan_sha256=asset['plan']['sha256'],
                          training_device=plan.config.device, evaluation_device=device,
                          test_cohort=cohort, stages=[], manifests={})
            history = []
            for stage in asset['stages']:
                path = Path(stage['checkpoint'])
                require(sha(path) == stage['checkpoint_sha256'], 'Selected checkpoint changed before loading')
                loaded = checkpoint.load_checkpoint(path, plan.spec, expected_kind='canonical', expected_stage=stage['stage'])
                provenance = checkpoint_identity(loaded, asset, stage, plan)
                model = loaded.model.to(device)
                model.eval()
                require(all(p.dtype == torch.float32 for p in model.parameters()), 'Held-out inference requires FP32 model parameters')
                predictions = collect_stage_predictions(model, plan.spec, provider.eval_loaders(stage['stage']), stage['stage'])
                checker = getattr(provider, 'assert_quarantine_within_budget', None)
                if checker is not None:
                    checker()
                target = folder / f"test_{stage['stage']}.parquet"
                details = save_predictions(predictions, plan.spec, target, 'test')
                write(folder / f"test_{stage['stage']}_per_class.json", details)
                report = evaluate_stage(plan.spec, stage['stage'], predictions, history=history)
                history.append(report.history_entry())
                summary = folder / f"test_{stage['stage']}_summary.json"
                write(summary, {**report.to_dict(), 'checkpoint_model_sha256': loaded.model_state_sha256,
                                'checkpoint_run_provenance': provenance, 'selection_sha256': lock['selection_sha256']})
                data, inputs = load_stage(target, protocol, stage['stage'], manifests, split='test', test_cohort=cohort)
                verify_stage_report(data, protocol, stage['stage'], Path(asset['run_directory']), folder, split='test')
                result['manifests'].update(inputs)
                require(sha(path) == stage['checkpoint_sha256'], 'Checkpoint changed during held-out evaluation')
                result['stages'].append(dict(stage=stage['stage'], path=str(target.relative_to(output)), sha256=sha(target),
                    summary=str(summary.relative_to(output)), summary_sha256=sha(summary),
                    checkpoint_sha256=stage['checkpoint_sha256'], model_state_sha256=loaded.model_state_sha256))
                del model, loaded, predictions, data
            write(folder / 'evaluation_provenance.json', dict(**lock, partition='internal_test', **result))
            index['runs'][run_id] = result
        require(runtime_fingerprint(code) == asset['runtime']['code_sha256'], 'Runtime changed during held-out evaluation')
    # Recheck all source locks after the complete readout, before publishing an index.
    _, _, final_lock = load_lock(selection_path)
    require(final_lock == lock, 'Development lock changed during test readout')
    write(output / 'index.json', index)
    return index


def csv_output(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def summarize(problems):
    averaged = [row for row in problems if row['A_status'] == 'SELECTED']
    constrained = [row for row in problems if row['C_status'] == 'SELECTED']
    paired = [row for row in problems if row['A_status'] == row['C_status'] == 'SELECTED']
    return dict(problems=len(problems), averaged_selected=len(averaged), constrained_feasible=len(constrained),
                averaged_test_loss_gt_5pp=sum(row['A_test_Fws'] > .05 for row in averaged),
                constrained_test_loss_gt_5pp=sum(row['C_test_Fws'] > .05 for row in constrained),
                paired_problems=len(paired),
                mean_test_Fws_reduction_pp=float(np.mean([row['test_Fws_reduction_pp'] for row in paired])) if paired else None,
                mean_test_mAP_cost_pp=float(np.mean([row['test_mAP_cost_pp'] for row in paired])) if paired else None)


def analyze(selection_path, inference_path, output):
    output = fresh_output(output)
    selection, assets, lock = load_lock(selection_path)
    inference_path = Path(inference_path).resolve()
    index = read(inference_path)
    require(index.get('schema_version') == 1 and index.get('partition') == 'internal_test', 'Expected internal held-out inference index')
    require(all(index.get(key) == value for key, value in lock.items()), 'Held-out inference belongs to another development lock')
    require(set(index['runs']) == set(assets), 'Held-out output omits or adds a selected run')
    points, populations, inputs = {}, {}, {}
    for run_id, asset in assets.items():
        result = index['runs'][run_id]
        require(result['run_id'] == run_id and result['seed'] == asset['seed'], 'Held-out run/seed mismatch')
        for field, value in (('protocol_sha256', asset['protocol']['sha256']), ('plan_sha256', asset['plan']['sha256']),
                             ('code_sha256', asset['runtime']['code_sha256'])):
            require(result[field] == value, 'Held-out identity changed: ' + field)
        plan = read(asset['plan']['path'])
        cohort = plan['data'].get('test_cohort', 'silver')
        require(result['test_cohort'] == cohort, 'Test cohort differs from frozen training plan')
        protocol = read(asset['protocol']['path'])
        manifests = resolve(Path(asset['plan']['path']).parent, plan['data']['manifest_dir'])
        require([r['stage'] for r in result['stages']] == [r['stage'] for r in asset['stages']], 'Held-out stage coverage differs')
        stage_data = {}
        for recorded, stage in zip(result['stages'], asset['stages']):
            require(recorded['checkpoint_sha256'] == stage['checkpoint_sha256'] and recorded['model_state_sha256'] == stage['model_state_sha256'],
                    'Held-out checkpoint differs from development choice')
            path, summary = [(inference_path.parent / recorded[key]).resolve() for key in ('path', 'summary')]
            require(path.is_relative_to(inference_path.parent) and summary.is_relative_to(inference_path.parent), 'Inference paths escape output directory')
            require(sha(path) == recorded['sha256'] and sha(summary) == recorded['summary_sha256'], 'Held-out predictions/report changed')
            report = read(summary)
            require(report['checkpoint_model_sha256'] == stage['model_state_sha256'] and report['selection_sha256'] == lock['selection_sha256'],
                    'Held-out report model/selection identity changed')
            data, bound = load_stage(path, protocol, stage['stage'], manifests, split='test', test_cohort=cohort)
            require(all(result['manifests'].get(name) == value for name, value in bound.items()), 'Held-out manifest identity changed')
            verify_stage_report(data, protocol, stage['stage'], Path(asset['run_directory']), summary.parent, split='test')
            stage_data[stage['stage']] = data
            inputs[str(path)] = recorded['sha256']; inputs[str(summary)] = recorded['summary_sha256']
        points[run_id] = metrics(protocol, stage_data, split='test')
        populations[run_id] = canonical_hash({'classes': protocol['global_classes'], 'anchors': asset['anchors'],
            'stages': {stage: {source: {key: value[key].tolist() for key in ('ids', 'patients', 'y', 'mask')}
                                for source, value in data.items()} for stage, data in stage_data.items()}})
    decisions = [{**row, **points[row['run_id']]} if row['status'] == 'SELECTED' else dict(row) for row in selection['decisions']]
    problems = []
    for condition in selection['conditions']:
        for seed in condition['seeds']:
            pair = {row['rule']: row for row in decisions if row['condition'] == condition['name'] and row['seed'] == seed}
            row = dict(condition=condition['name'], seed=seed)
            for rule in ('A', 'C'):
                choice = pair[rule]
                row.update({rule + '_status': choice['status'], rule + '_run_id': choice['run_id'], rule + '_config_key': choice['config_key']})
                if choice['status'] == 'SELECTED':
                    row.update({rule + '_' + key: value for key, value in points[choice['run_id']].items()})
            if pair['A']['status'] == pair['C']['status'] == 'SELECTED':
                require(populations[pair['A']['run_id']] == populations[pair['C']['run_id']], 'Paired choices have different test cohorts/labels/masks/heads')
                row.update(test_Fws_reduction_pp=100*(pair['A']['test_Fws']-pair['C']['test_Fws']),
                           test_mAP_cost_pp=100*(pair['A']['test_mAP']-pair['C']['test_mAP']))
            problems.append(row)
    summary = dict(schema_version=1, **summarize(problems),
                   by_condition={c['name']: summarize([r for r in problems if r['condition'] == c['name']]) for c in selection['conditions']},
                   test_loss_limit_fraction=.05, metrics_unit='fraction unless explicitly suffixed _pp',
                   selection_recomputed=False, historical_values_required=False,
                   scope='held-out consequences of the fixed internal-development choices; no external cohorts')
    output.mkdir(parents=True)
    csv_output(output / 'selection_decisions.csv', decisions)
    csv_output(output / 'selection_problems.csv', problems)
    csv_output(output / 'test_metrics.csv', [dict(run_id=run_id, **value) for run_id, value in points.items()])
    write(output / 'summary.json', summary)
    write(output / 'input_identity.json', dict(**lock, inference_index_sha256=sha(inference_path), test_files=inputs))
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    for name in ('infer', 'analyze'):
        sub = commands.add_parser(name)
        sub.add_argument('--selection', required=True, type=Path, help='Frozen prepare_selection output selection.json')
        sub.add_argument('--output', required=True, type=Path, help='New private output directory')
        if name == 'infer':
            sub.add_argument('--device', default='cpu', help='Independent evaluation device; training plan remains frozen')
        else:
            sub.add_argument('--inference', required=True, type=Path, help='Held-out infer output index.json')
    args = parser.parse_args()
    result = (infer(args.selection, args.output, device=args.device) if args.command == 'infer' else
              analyze(args.selection, args.inference, args.output))
    print(json.dumps({'output': str(args.output), 'evaluated_runs': len(result['runs'])} if args.command == 'infer' else result, indent=2))


if __name__ == '__main__':
    main()
