"""Freeze new development choices and connect them to external evaluation.

Reads the standard remcil development Parquets and their bound manifests. It
does not read test predictions, construct models, or start training/inference.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

from analyze import rank
from fit_thresholds import fit
from selection import select, source_balanced_average

ROOT = Path(__file__).resolve().parents[2]
CLASSES = ['Lung Opacity', 'Cardiomegaly', 'Atelectasis', 'Pleural Effusion', 'Consolidation']
MONITORED = ['Cardiomegaly', 'Pleural Effusion']
PAPER_EXTERNAL_CONDITIONS = ['Pool 14', 'Pool 20', 'MAS family', 'DINO initialization']
SOURCES = {'native_2d': ('cxr', 'mimic'), 'native_3d': ('ct', 'ctrate')}


def read(path):
    return json.loads(Path(path).read_text())


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 << 20), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write(path, value):
    with Path(path).open('x') as handle:
        json.dump(value, handle, indent=2, allow_nan=False)
        handle.write('\n')


def anonymize(source, value):
    return hashlib.sha256(('MD-MCIL-v1:' + source + ':' + str(value)).encode()).hexdigest()


def resolve(base, value):
    path = Path(value)
    return path.resolve() if path.is_absolute() else (base / path).resolve()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stage_definition(protocol):
    classes = protocol['global_classes']
    stages = [row['name'] for row in protocol['stages']]
    introduced = [name for row in protocol['stages'] for name in row['introduced_classes']]
    require(introduced == classes, 'Stage heads must follow the declared global class order')
    require(all(name in classes for name in CLASSES), 'The five external findings must exist in the protocol')
    anchors = {name: next(row['name'] for row in protocol['stages'] if name in row['introduced_classes']) for name in MONITORED}
    return classes, stages, anchors


def load_stage(path, protocol, stage, manifests, *, split='dev', test_cohort='silver'):
    """Check every evaluation row against its source manifest before aggregation."""
    require(split in ('dev', 'test'), 'Only development or held-out test predictions are accepted')
    require(test_cohort in ('silver', 'expert'), 'Unknown internal CXR test cohort')
    label = 'development' if split == 'dev' else 'test'
    records = pq.read_table(path).to_pylist()
    require(records and all(row['split'] == split and row['stage'] == stage and
                            row.get('checkpoint_stage', stage) == stage for row in records),
            f'Only {label} predictions for the declared stage are accepted')
    classes, stages, _ = stage_definition(protocol)
    previous = protocol['stages'][:stages.index(stage) + 1]
    width = sum(len(row['introduced_classes']) for row in previous)
    # ProtocolSpec.evaluation_class_indices uses the whole protocol's source
    # supervision union, intersected with the currently visible head.
    observed = {source: {c for row in protocol['stages'] for c in row['supervised_classes_by_source'][source]} for source in SOURCES}
    require({row['source'] for row in records} == set(SOURCES), 'Both source populations are required')
    output, inputs = {}, {}
    for source, (short, prefix) in SOURCES.items():
        name = (f'{prefix}_{stage.lower()}_dev' if split == 'dev' else
                f'mimic_{test_cohort}_test' if source == 'native_2d' else 'ctrate_test')
        manifest = manifests / (name + '.parquet')
        digest = sha(manifest)
        require(digest == protocol['data_binding']['manifest_sha256'][name], label.capitalize() + ' manifest changed: ' + name)
        rows = pq.read_table(manifest).to_pylist()
        mapping = {}
        for row in rows:
            if row['exclusion_reason']:
                continue
            # The fixed test manifests carry the final-stage encoding and are
            # evaluated with each cumulative head; they are not stage-specific.
            expected_stage = stage if split == 'dev' else stages[-1]
            require(row['stage_id'] == expected_stage and row['benchmark_split'] == split,
                    label.capitalize() + ' manifest stage/split mismatch')
            key = anonymize(source, row['scan_id'] or row['study_id'])
            require(key not in mapping, 'Duplicate native study/scan identity in ' + label + ' manifest')
            mapping[key] = row
        group = sorted((r for r in records if r['source'] == source), key=lambda r: r['sample_id'])
        ids = [r['sample_id'] for r in group]
        require(len(ids) == len(set(ids)) and set(ids) == set(mapping), 'Prediction cohort differs from included ' + label + ' cohort')
        patients, y, mask, logits, probabilities, frontal = [], [], [], [], [], []
        for row in group:
            native = mapping[row['sample_id']]
            require(row['patient_id'] == anonymize(source, native['patient_id']), 'Prediction patient identity mismatch')
            require(list(row['class_ids']) == list(range(width)), 'Wrong cumulative head/class order')
            expected_mask = [native['source_valid_label_mask'][j] == '1' and classes[j] in observed[source] for j in range(width)]
            expected_y = [int(native['global_target_vector'][j]) if expected_mask[j] else 0 for j in range(width)]
            require(list(row['valid_masks']) == expected_mask and list(row['targets']) == expected_y,
                    'Prediction targets/masks disagree with the declared source manifest')
            z, p = np.asarray(row['logits'], float), np.asarray(row['probabilities'], float)
            require(z.shape == p.shape == (width,) and np.isfinite(z).all() and np.isfinite(p).all(), 'Invalid prediction shape or nonfinite score')
            require(((p >= 0) & (p <= 1)).all(), 'Probabilities must be in [0,1]')
            expected_p = 1 / (1 + np.exp(-np.clip(z, -80, 80)))
            require(np.allclose(p, expected_p, rtol=1e-6, atol=2e-7), 'Probabilities must apply sigmoid once to the stored logits')
            patients.append(row['patient_id']); y.append(expected_y); mask.append(expected_mask); logits.append(z); probabilities.append(p)
            frontal.append(source != 'native_2d' or native['selected_view'] in ('AP', 'PA', 'frontal_ap', 'frontal_pa'))
        output[source] = {'ids': np.asarray(ids), 'patients': np.asarray(patients), 'y': np.asarray(y),
                          'mask': np.asarray(mask, bool), 'z': np.asarray(logits), 'p': np.asarray(probabilities),
                          'frontal': np.asarray(frontal, bool)}
        inputs[name] = {'path': str(manifest), 'sha256': digest}
    return output, inputs


def metrics(protocol, stage_data, *, split='dev'):
    require(split in ('dev', 'test'), 'Unknown metric partition')
    classes, stages, anchors = stage_definition(protocol)
    cells = {}
    for stage, sources in stage_data.items():
        for source, data in sources.items():
            for j in range(data['y'].shape[1]):
                keep = data['mask'][:, j]
                labels = data['y'][keep, j]
                # Original internal AP, like AUROC, requires both label classes.
                values = rank(labels, data['z'][keep, j]) if len(labels) and 0 < labels.sum() < len(labels) else [np.nan, np.nan]
                cells[stage, source, j] = dict(AP=float(values[0]), AUROC=float(values[1]))
    final = stages[-1]
    last = {(source, j): v for (stage, source, j), v in cells.items() if stage == final}
    legal = {source: {c for st in protocol['stages'] for c in st['supervised_classes_by_source'][source]} for source in SOURCES}
    selected = {(s, j): v for (s, j), v in last.items() if classes[j] in legal[s]}
    require(all(math.isfinite(x) for value in selected.values() for x in value.values()), 'Undefined final source/class metric; do not silently change averaging population')
    result = {}
    for metric, key in [('AP', 'mAP'), ('AUROC', 'macro_AUROC')]:
        means = [np.mean([value[metric] for (source, j), value in selected.items() if j == cls]) for cls in range(len(classes))]
        require(np.isfinite(means).all(), 'A declared final class has no valid source')
        result['dev_' + key] = float(np.mean(means))
        result['dev_source_balanced_' + metric] = source_balanced_average(
            [dict(source=s, class_id=j, **v) for (s, j), v in selected.items()], metric)
    losses = []
    for finding in MONITORED:
        j, anchor = classes.index(finding), anchors[finding]
        for source in SOURCES:
            first, end = stage_data[anchor][source], stage_data[final][source]
            for field in ('ids', 'patients'):
                require(np.array_equal(first[field], end[field]), 'Monitored development population changes across stages')
            require(np.array_equal(first['y'][:, j], end['y'][:, j]) and np.array_equal(first['mask'][:, j], end['mask'][:, j]), 'Monitored targets or masks change across stages')
            loss = cells[anchor, source, j]['AUROC'] - last[source, j]['AUROC']
            require(math.isfinite(loss), 'Monitored cell lacks both positive and negative support')
            result['dev_loss_' + ('CM' if finding == 'Cardiomegaly' else 'PE') + '_' + ('CXR' if source == 'native_2d' else 'CT')] = loss
            losses.append(loss)
    result.update(dev_Fws=max(losses), dev_Fmean=float(np.mean(losses)))
    old = len(classes) - len(protocol['stages'][-1]['introduced_classes'])
    forgetting = []
    for j in range(old):
        history = []
        for stage in stages:
            valid = [cells[stage, source, j]['AP'] for source in SOURCES
                     if classes[j] in legal[source] and (stage, source, j) in cells]
            require(not valid or np.isfinite(valid).all(), 'Undefined historical source/class AP; do not change averaging population')
            history.append(float(np.mean(valid)) if valid else None)
        require(history[-1] is not None and any(v is not None for v in history[:-1]), 'Old-class AP history is incomplete')
        forgetting.append(max(v for v in history[:-1] if v is not None) - history[-1])
    result['dev_AP_forgetting'] = float(np.mean(forgetting))
    return result if split == 'dev' else {key.replace('dev_', 'test_', 1): value for key, value in result.items()}


def tensor_hash(run_directory, evaluation, stage):
    options = [(evaluation / f'dev_{stage}_summary.json', 'checkpoint_model_sha256'),
               (run_directory / 'reports' / f'stage_{stage}.json', 'canonical_model_state_sha256')]
    found = []
    for path, key in options:
        if path.is_file() and key in read(path):
            found.append(str(read(path)[key]))
    if not found:
        manifest = read(run_directory / 'run_manifest.json')
        found.append(manifest['stage_anchors'][stage])
    require(len(set(found)) == 1 and len(found[0]) == 64, 'Missing or inconsistent canonical model digest')
    return found[0]


def verify_run_identity(row, plan, protocol, run_directory, evaluation, stages):
    """Bind the original writer's run identity before using its dev scores."""
    path = evaluation / 'evaluation_provenance.json'
    if path.is_file():
        evidence = read(path)
        config = evidence['common_config']
        protocol_sha = hashlib.sha256(json.dumps(protocol, sort_keys=True,
                       separators=(',', ':'), ensure_ascii=False).encode()).hexdigest()
        require(evidence['split'] == 'dev' and evidence['protocol_sha256'] == protocol_sha,
                'Evaluation provenance has a different split or protocol')
        require(Path(evidence['run_directory']).resolve() == run_directory,
                'Evaluation provenance belongs to a different run directory')
        require(evidence['data_config'] == plan['data'], 'Evaluation data binding differs from the plan')
    else:
        path = run_directory / 'run_manifest.json'
        require(path.is_file(), 'Completed run manifest or independent evaluation provenance required')
        evidence = read(path)
        config = evidence['config']
        require(evidence['run_id'] == row['run_id'] and evidence['protocol_snapshot'] == protocol,
                'Run manifest belongs to a different run or protocol')
        require([s['stage'] for s in evidence['stages']] == stages,
                'Run manifest is not a completed cumulative trajectory')
        require(set(evidence['stage_anchors']) == set(stages), 'Run manifest lacks stage anchors')
        for stage in stages:
            require(evidence['stage_anchors'][stage] == tensor_hash(run_directory, evaluation, stage),
                    'Stage model identity disagrees with the completed run manifest')
    for key in ('run_id', 'model_init_seed', 'head_init_seed'):
        require(config[key] == plan['run'][key], 'Evaluation/run identity differs from plan: ' + key)
    return {str(path): sha(path)}


def verify_stage_report(data, protocol, stage, run_directory, evaluation, *, split='dev'):
    require(split in ('dev', 'test'), 'Unknown stage-report partition')
    label = 'Development' if split == 'dev' else 'Test'
    path = evaluation / f'{split}_{stage}_summary.json'
    if path.is_file():
        report = read(path)
    else:
        path = run_directory / 'reports' / f'stage_{stage}.json'
        report = read(path)['dev_evaluation' if split == 'dev' else 'evaluation']
    require(report and report['stage'] == stage, 'Missing ' + label.lower() + ' stage report')
    values = {(r['class_index'], source): value for r in report['per_class']
              for source, value in r['per_source'].items()}
    legal = {source: {c for st in protocol['stages'] for c in st['supervised_classes_by_source'][source]}
             for source in SOURCES}
    expected = set()
    for source, predictions in data.items():
        for j in range(predictions['y'].shape[1]):
            if protocol['global_classes'][j] not in legal[source]:
                continue
            key = (j, source); expected.add(key)
            keep = predictions['mask'][:, j]
            y = predictions['y'][keep, j]
            ap = rank(y, predictions['z'][keep, j])[0] if len(y) and 0 < y.sum() < len(y) else np.nan
            value = values.get(key)
            require(key in values and ((not math.isfinite(ap) and (value is None or not math.isfinite(value)))
                    or (value is not None and math.isclose(ap, value, rel_tol=1e-8, abs_tol=1e-10))),
                    label + ' predictions disagree with their original stage report')
    require(set(values) == expected, label + ' stage report has a different legal source/class set')
    return {str(path): sha(path)}


def load_run(row, base, *, keep_data=False, hash_checkpoints=False):
    plan_path = resolve(base, row['plan'])
    plan = read(plan_path)
    require(plan['run']['model_init_seed'] == row['seed'] and plan['run']['head_init_seed'] == row['seed'], 'Run seed differs from its plan')
    require(plan['run']['run_id'] == row['run_id'], 'Run identity differs from its plan')
    protocol_path = resolve(plan_path.parent, plan['protocol'])
    protocol = read(protocol_path)
    classes, stages, anchors = stage_definition(protocol)
    run_directory = resolve(base, row['run_directory'])
    evaluation = resolve(base, row.get('evaluation_directory', str(run_directory / 'predictions')))
    manifests = resolve(plan_path.parent, plan['data']['manifest_dir'])
    data = {}
    identity = verify_run_identity(row, plan, protocol, run_directory, evaluation, stages)
    stage_assets = []
    for stage in stages:
        predictions = evaluation / f'dev_{stage}.parquet'
        data[stage], inputs = load_stage(predictions, protocol, stage, manifests)
        identity.update(verify_stage_report(data[stage], protocol, stage, run_directory, evaluation))
        identity[str(predictions)] = sha(predictions)
        identity.update({v['path']: v['sha256'] for v in inputs.values()})
        checkpoint = run_directory / 'checkpoints' / f'canonical_{stage}.pt'
        require(checkpoint.is_file(), 'Missing completed canonical checkpoint: ' + str(checkpoint))
        stage_assets.append({'stage': stage, 'checkpoint': str(checkpoint), 'checkpoint_sha256': sha(checkpoint) if hash_checkpoints else None,
                             'model_state_sha256': tensor_hash(run_directory, evaluation, stage)})
    row = dict(row, **metrics(protocol, data))
    row['_protocol'], row['_anchors'] = protocol, anchors
    if keep_data:
        row['_data'] = data
    row['_asset'] = {'run_id': row['run_id'], 'seed': row['seed'], 'loader': 'remcil_canonical',
                     'plan': {'path': str(plan_path), 'sha256': sha(plan_path)},
                     'run_directory': str(run_directory),
                     'data_config_sha256': hashlib.sha256(json.dumps(plan['data'], sort_keys=True,
                         separators=(',', ':'), ensure_ascii=False).encode()).hexdigest(),
                     'protocol': {'path': str(protocol_path), 'sha256': sha(protocol_path)},
                     'runtime': {'code_path': str(resolve(base, row['code_path']))},
                     'stages': stage_assets, 'anchors': anchors}
    row['_identity'] = {str(plan_path): sha(plan_path), str(protocol_path): sha(protocol_path), **identity}
    cohort = {stage: {source: {field: values[field].tolist()
                              for field in ('ids', 'patients', 'y', 'mask', 'frontal')}
                      for source, values in sources.items()}
              for stage, sources in data.items()}
    row['_cohort_sha256'] = hashlib.sha256(json.dumps(
        {'classes': classes, 'anchors': anchors, 'cohort': cohort},
        sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return row


def fit_run(row, output):
    protocol, anchors, data = row['_protocol'], row['_anchors'], row['_data']
    classes, stages, _ = stage_definition(protocol)
    config = {'partition': 'internal_development', 'sources': {}}
    for source, (short, _) in SOURCES.items():
        final = data[stages[-1]][source]
        cols = [classes.index(name) for name in CLASSES]
        first = np.full((len(final['ids']), len(CLASSES)), np.nan)
        keep = final['frontal']
        for finding, stage in anchors.items():
            anchor = data[stage][source]
            require(np.array_equal(anchor['ids'], final['ids']), 'Threshold anchor population mismatch')
            require(np.array_equal(anchor['frontal'], keep), 'Threshold frontal cohort changes across stages')
            first[:, CLASSES.index(finding)] = anchor['p'][:, classes.index(finding)]
        path = output / (short + '.npz')
        np.savez_compressed(path, sample_ids=final['ids'][keep], patient_ids=final['patients'][keep],
                            targets=final['y'][keep][:, cols], valid_mask=final['mask'][keep][:, cols],
                            first=first[keep], final=final['p'][keep][:, cols])
        config['sources'][short] = {'npz': str(path), 'classes': CLASSES, 'monitored': MONITORED,
                                   'label_views': {'internal': {'targets': 'targets', 'valid_mask': 'valid_mask'}},
                                   'fit_view': 'internal', 'runs': {row['run_id']: {'seed': row['seed'], 'anchors': anchors, 'first': 'first', 'final': 'final'}}}
    write(output / 'fit_config.json', config)
    return fit(config, output)


def add_validation(manifest, directory):
    """Add the 33 declared DINO/order trajectories produced by their runtime."""
    directory = Path(directory).resolve()
    names = {'D': 'DINO initialization', 'O_PE_EARLY': 'PE-early order',
             'O_RANDOM1': 'Random order 1', 'O_RANDOM2': 'Random order 2'}
    for order, condition in names.items():
        strengths = ['L0p25', 'L1p0'] if order == 'D' else ['L0p25', 'L0p5', 'L1p0']
        require(not any(c['name'] == condition for c in manifest['conditions']), 'Validation condition already included')
        manifest['conditions'].append({'name': condition, 'config_keys': strengths, 'seeds': [2027, 2028, 2029], 'epsilon': .02})
        for seed in (2027, 2028, 2029):
            for strength in strengths:
                run_id = f'{order}_s{seed}_{strength}'
                manifest['runs'].append({'run_id': run_id, 'config_key': strength, 'seed': seed,
                    'plan': str(directory / 'configs' / (run_id + '.json')),
                    'code_path': str(directory / 'code/src'),
                    'run_directory': str(directory / 'outputs' / run_id),
                    'evaluation_directory': str(directory / 'outputs' / run_id / 'predictions'),
                    'candidate_sets': [condition]})
    return manifest


def prepare(manifest_path, output, validation=None, external_conditions=None, averaged_criterion='max_mAP'):
    manifest_path, output = Path(manifest_path).resolve(), Path(output).resolve()
    manifest = read(manifest_path)
    require(averaged_criterion in ('max_mAP', 'max_source_balanced_AP'), 'Unsupported averaged selection criterion')
    require(manifest.get('schema_version') == 1 and manifest.get('partition') == 'internal_development', 'Declare schema_version 1 and internal_development inputs')
    require(not output.exists() and not output.is_relative_to(ROOT), 'Use a new private output directory outside the repository')
    if validation is not None:
        manifest = add_validation(manifest, validation)
    require(manifest['runs'] and manifest['conditions'], 'Nonempty runs and candidate conditions required')
    require(len({c['name'] for c in manifest['conditions']}) == len(manifest['conditions']), 'Condition names must be unique')
    condition_names = {c['name'] for c in manifest['conditions']}
    external_conditions = condition_names if external_conditions is None else set(external_conditions)
    require(external_conditions and external_conditions <= condition_names, 'External conditions must name existing selection problems')
    runs = [load_run(row, manifest_path.parent) for row in manifest['runs']]
    require(len({r['run_id'] for r in runs}) == len(runs), 'Run identities must be unique')
    decisions, pairs, selected, internal_selected = [], [], set(), set()
    for condition in manifest['conditions']:
        require(condition['config_keys'] and len(set(condition['config_keys'])) == len(condition['config_keys']), 'Empty or duplicate condition member')
        require(condition['seeds'] and len(set(condition['seeds'])) == len(condition['seeds'])
                and all(isinstance(seed, int) and not isinstance(seed, bool) for seed in condition['seeds']), 'Unique integer seeds required')
        for seed in condition['seeds']:
            members = [r for r in runs if condition['name'] in r['candidate_sets'] and r['config_key'] in condition['config_keys'] and r['seed'] == seed]
            require(len(members) == len(condition['config_keys']) and {r['config_key'] for r in members} == set(condition['config_keys']), 'Missing or duplicate candidate in declared condition: ' + condition['name'])
            require(len({r['_cohort_sha256'] for r in members}) == 1, 'Candidates in one selection problem must share development cohorts, labels, masks and stage heads')
            chosen = {}
            for rule, criterion in [('A', averaged_criterion), ('C', 'constrained')]:
                choice = select(members, criterion, condition.get('epsilon', .02))
                decision = {'condition': condition['name'], 'seed': seed, 'rule': rule, **choice, 'run_id': None}
                if choice['status'] == 'SELECTED':
                    chosen[rule] = next(r['run_id'] for r in members if r['config_key'] == choice['config_key'])
                    decision['run_id'] = chosen[rule]
                    internal_selected.add(chosen[rule])
                    if condition['name'] in external_conditions:
                        selected.add(chosen[rule])
                decisions.append(decision)
            if set(chosen) == {'A', 'C'} and condition['name'] in external_conditions:
                pairs.append({'pool': condition['name'], 'seed': seed, **chosen})
    selected_runs = [r for r in runs if r['run_id'] in selected]
    # The inference module supplies the same version fingerprint it enforces at load time.
    sys.path.insert(0, str(ROOT / 'experiments/external_evaluation'))
    from inference import runtime_fingerprint
    code_hashes = {}
    candidates, internal_assets = [], []
    for row in runs:
        asset = row['_asset']
        code = asset['runtime']['code_path']
        if code not in code_hashes:
            code_hashes[code] = runtime_fingerprint(Path(code))
        asset['runtime']['code_sha256'] = code_hashes[code]
        candidates.append({key: row[key] for key in ('run_id', 'config_key', 'seed', 'candidate_sets')} |
                          {key: asset[key] for key in ('plan', 'run_directory', 'protocol', 'runtime', 'data_config_sha256')})
        if row['run_id'] in internal_selected:
            for stage in asset['stages']:
                stage['checkpoint_sha256'] = sha(stage['checkpoint'])
            internal_assets.append(asset)
    # External and internal catalogs share the same selected asset objects and
    # file digests; a checkpoint shared by conditions is hashed only once here.
    assets = [r['_asset'] for r in selected_runs]
    output.mkdir(parents=True)
    write(output / 'input_identity.json', {r['run_id']: r['_identity'] for r in runs})
    write(output / 'internal_test_catalog.json', {'schema_version': 1, 'partition': 'internal_development',
          'candidates': candidates, 'runs': internal_assets})
    catalog = {'schema_version': 1, 'runs': assets}
    write(output / 'catalog.json', catalog)
    thresholds = {'partition': 'internal_development', 'sources': {s: {} for s in ('cxr', 'ct')},
                  'inputs': {}, 'run_metadata': {}, 'comparison': 'p >= threshold', 'external_labels_used': False,
                  'catalog_sha256': sha(output / 'catalog.json')}
    for index, row in enumerate(selected_runs):
        folder = output / 'internal_predictions' / str(index)
        folder.mkdir(parents=True)
        reloaded = load_run(row, manifest_path.parent, keep_data=True)
        require(reloaded['_identity'] == row['_identity'], 'Development inputs changed after model selection')
        fitted = fit_run(reloaded, folder)
        for source in thresholds['sources']:
            thresholds['sources'][source].update(fitted['sources'][source])
        thresholds['inputs'][row['run_id']] = fitted['inputs']
        thresholds['run_metadata'][row['run_id']] = {
            'seed': row['seed'], 'protocol_sha256': row['_asset']['protocol']['sha256'],
            'catalog_stage_hashes': {st['stage']: st['checkpoint_sha256'] for st in row['_asset']['stages']}}
    write(output / 'thresholds.json', thresholds)
    write(output / 'selection.json', {'schema_version': 1, 'partition': 'internal_development',
          'catalog_sha256': sha(output / 'catalog.json'), 'pairs': pairs, 'decisions': decisions,
          'internal_test_catalog_sha256': sha(output / 'internal_test_catalog.json'),
          'input_identity_sha256': sha(output / 'input_identity.json'),
          'input_manifest_sha256': sha(manifest_path), 'conditions': manifest['conditions'],
          'external_conditions': sorted(external_conditions), 'averaged_criterion': averaged_criterion})
    flat = [{k: v for k, v in r.items() if k.startswith('dev_') or k in ('run_id', 'seed', 'config_key')} for r in runs]
    for row, original in zip(flat, runs):
        row['candidate_sets'] = ' | '.join(original['candidate_sets'])
    with (output / 'candidate_scores.csv').open('x', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    return {'candidate_runs': len(runs), 'decisions': len(decisions), 'paired_comparisons': len(pairs),
            'selected_models': len(assets), 'test_predictions_read': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=Path, required=True, help='JSON mapping completed local runs to frozen candidate sets')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--validation', type=Path, help='Materialized validation directory; adds all 33 DINO/order trajectories')
    parser.add_argument('--external-condition', action='append', help='Repeat to override the external subset; default: available Pool 14/20, MAS family and DINO initialization conditions')
    parser.add_argument('--averaged-criterion', choices=['max_mAP', 'max_source_balanced_AP'], default='max_mAP', help='Use a separate output directory for the source-balanced AP sensitivity analysis')
    args = parser.parse_args()
    available = {c['name'] for c in read(args.runs)['conditions']}
    if args.validation:
        available.add('DINO initialization')
    external = args.external_condition or [name for name in PAPER_EXTERNAL_CONDITIONS if name in available]
    print(json.dumps(prepare(args.runs, args.output, args.validation, external, args.averaged_criterion), indent=2))


if __name__ == '__main__':
    main()
