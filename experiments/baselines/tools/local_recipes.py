"""Resolve original experiment recipes, including historical seed-2027 runs."""
from __future__ import annotations
import copy
import hashlib
import json
import re
from pathlib import Path

REL = Path('MD-MCIL/independent_runs/isbi_multiseed_20260928T034920Z')
BASE_METHODS = ('vanilla', 'ewc', 'si', 'mas', 'lwf', 'er', 'derpp', 'agem',
                'mir', 'rclp', 'rebll', 'rldam', 'mas_lambda_0p5', 'mas_lambda_0p25')


def read(path):
    return json.loads(Path(path).read_text())


def original_reference(workspace, method, family='four', system='U', source='all'):
    refs_path = workspace / REL / 'references.json'
    refs = read(refs_path)
    matches = [r for r in refs if r['family'] == family and r['method'] == method
               and r['system'] == system and r['source'] == source]
    if len(matches) != 1:
        raise ValueError('No unique recorded original reference for ' + repr((family, method, system, source)))
    ref = copy.deepcopy(matches[0])
    path = Path(ref['reference_path']) / 'resolved_config.json'
    original = read(path)
    return ref, original, path


def native_recipe(workspace, method, seed=2027, family='four'):
    """Recover actual native hyperparameters rather than infer from a later seed."""
    if seed == 2027:
        ref, original, path = original_reference(workspace, method, family)
        parameters = copy.deepcopy(original['method'])
        if method in ('ewc', 'si'):
            config = {'schema_version': 1, 'method': method, 'study': True,
                      'strength': parameters['lambda_ewc' if method == 'ewc' else 'strength'],
                      'variant': parameters.get('study_variant', 'original')}
        else:
            config = {'schema_version': 1, 'method': method, 'method_hyperparameters': parameters}
        plan = {'schema_version': 1, 'run': original['run'], 'data': original['data'],
                'protocol': str(Path(original['data']['manifest_dir']).parent / 'protocol.json')}
        plan['run'].setdefault('output_dir', str(workspace / 'local_runs'))
        job = {**ref, 'family': family, 'source': 'all', 'system': 'U', 'method': method,
               'seed': seed, 'kind': 'cil', 'expected_updates': [9050, 6040, 6040, 6040],
               'recipe_origin': {'resolved_config': str(path),
                   'resolved_config_sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                   'construction': 'original native fixed-budget run configuration'}}
        job['_inline_plan'], job['_inline_method'] = plan, config
        return job
    path = workspace / REL / 'configs' / f'isbi_{family}_U_{method}_all_s{seed}_job.json'
    job = read(path)
    job['_inline_plan'] = read(job['plan'])
    job['_inline_method'] = read(job['method_config'])
    return job


def job_recipe(workspace, template):
    path = workspace / REL / 'configs' / (template + '_job.json')
    if path.exists():
        return read(path)
    match = re.fullmatch(r'isbi_four_U_([a-z0-9_]+)_all_s2027', template)
    if not match or match[1] not in BASE_METHODS:
        raise ValueError('Unknown original job recipe: ' + template)
    return native_recipe(workspace, match[1])


def plan_for(job):
    return copy.deepcopy(job['_inline_plan'] if '_inline_plan' in job else read(job['plan']))


def method_for(job):
    return copy.deepcopy(job['_inline_method'] if '_inline_method' in job else read(job['method_config']))
