"""Verify shared T0 semantics across locally reconstructed protocols.

Only metadata and pixel-cache bytes are read. No model or patient-label rows are
written. Receipts contain private input/cache paths and hashes and stay outside
the repository.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

TRAIN_KEYS = ('model_config', 'optimizer', 'epochs_per_stage', 'batch_size',
              'base_data_order_seed', 'model_init_seed', 'head_init_seed',
              'warmup_ratio', 'min_lr_ratio', 'drop_last')
IDENTITY_COLUMNS = ('source_dataset', 'native_dimension', 'patient_id', 'study_id',
                    'dicom_id', 'scan_id', 'reconstruction_id', 'raw_path',
                    'benchmark_split', 'stage_id', 'selected_view',
                    'selected_reconstruction', 'qc_status', 'exclusion_reason',
                    'preprocessing_id', 'raw_checksum')
VECTOR_COLUMNS = ('global_target_vector', 'source_valid_label_mask',
                  'introduced_label_mask', 'train_supervision_mask', 'shared_class_mask')


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for data in iter(lambda: f.read(8 << 20), b''):
            h.update(data)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def cache_path(plan, row):
    value = Path(row['processed_path'])
    if value.is_absolute():
        return value
    dimension = row['native_dimension']
    if dimension not in (2, 3, '2', '3', '2d', '3d', 'native_2d', 'native_3d'):
        raise ValueError('Unknown native dimension in T0 manifest')
    key = 'image_cache_dir' if dimension in (2, '2', 'native_2d', '2d') else 'volume_cache_dir'
    return Path(plan['data'][key]) / value


def projected_rows(path, plan, protocol, head, cache_hashes):
    import pyarrow.parquet as pq
    indices = [protocol['global_classes'].index(name) for name in head]
    normalized = []
    for row in pq.read_table(path).to_pylist():
        values = {key: row.get(key) for key in IDENTITY_COLUMNS}
        for key in VECTOR_COLUMNS:
            vector = row.get(key)
            if vector is None:
                raise ValueError('T0 manifest lacks ' + key)
            if len(vector) != len(protocol['global_classes']):
                raise ValueError('T0 label vector does not match its ontology')
            values[key] = ''.join(str(int(vector[index])) for index in indices)
        # Excluded records have no training exposure, even when an old release
        # archived a nonzero raw train mask on that excluded row.
        if row.get('exclusion_reason'):
            values['train_supervision_mask'] = '0' * len(head)
        checksum = row.get('processed_checksum')
        if not row.get('exclusion_reason'):
            if not row.get('processed_path') or not checksum:
                raise ValueError('Included T0 record lacks a bound pixel cache')
            pixel = cache_path(plan, row).resolve()
            if str(pixel) not in cache_hashes:
                cache_hashes[str(pixel)] = sha(pixel)
            observed = cache_hashes[str(pixel)]
            if observed != checksum:
                raise ValueError('T0 cache differs from its manifest: ' + str(pixel))
        values['processed_checksum'] = checksum
        normalized.append(values)
    return normalized


def compare(source_plan, target_plan):
    source_plan, target_plan = Path(source_plan).resolve(), Path(target_plan).resolve()
    plans = [read(source_plan), read(target_plan)]
    protocols = [read(plan['protocol']) for plan in plans]
    for key in TRAIN_KEYS:
        if plans[0]['run'][key] != plans[1]['run'][key]:
            raise ValueError('T0 training setting differs: ' + key)
    # Future classes may move between stages. T0 output slots and source
    # supervision must remain identical; a hidden head permutation is forbidden.
    head = protocols[0]['stages'][0]['introduced_classes']
    if head != protocols[1]['stages'][0]['introduced_classes']:
        raise ValueError('T0 head ontology/order differs')
    for protocol in protocols:
        if protocol['global_classes'][:len(head)] != head:
            raise ValueError('T0 classes are not the cumulative-head prefix')
    for key in ('sources', 'source_sampling', 'supervision_policy'):
        if protocols[0][key] != protocols[1][key]:
            raise ValueError('T0 protocol semantics differ: ' + key)
    if protocols[0]['stages'][0] != protocols[1]['stages'][0]:
        raise ValueError('T0 source supervision differs')
    names = [{n for n in p['data_binding']['manifest_sha256'] if '_t0_' in n}
             for p in protocols]
    if names[0] != names[1] or not names[0]:
        raise ValueError('T0 manifest sets differ or are empty')
    files = {str(p): sha(p) for p in [source_plan, target_plan]}
    files.update({str(Path(plan['protocol']).resolve()): sha(plan['protocol']) for plan in plans})
    checks, cache_hashes = [], {}
    for name in sorted(names[0]):
        paths = [Path(plan['data']['manifest_dir']) / (name + '.parquet') for plan in plans]
        hashes = [sha(path) for path in paths]
        for protocol, value in zip(protocols, hashes):
            if value != protocol['data_binding']['manifest_sha256'][name]:
                raise ValueError('T0 protocol hash binding changed: ' + name)
        tables = [projected_rows(path, plan, protocol, head, cache_hashes)
                  for path, plan, protocol in zip(paths, plans, protocols)]
        if tables[0] != tables[1]:
            raise ValueError('T0 ordered cases, labels, masks, exclusions or pixels differ: ' + name)
        semantic = hashlib.sha256(json.dumps(tables[0], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        files.update({str(p.resolve()): h for p, h in zip(paths, hashes)})
        checks.append({'cohort': name, 'paths': [str(p.resolve()) for p in paths],
                       'file_sha256': hashes, 'rows': len(tables[0]), 'semantic_sha256': semantic})
    return {'status': 'PASS', 'source_plan': str(source_plan), 'target_plan': str(target_plan),
            'head_classes': head, 'checks': checks, 'files': files,
            'pixel_files': cache_hashes, 'pixels_verified': len(cache_hashes),
            'scope': 'T0 only; ordered identities, current labels/masks/exclusions, actual pixel bytes and training configuration'}


def verify_receipt(path):
    result = read(path)
    if result.get('status') != 'PASS':
        raise ValueError('T0 semantics receipt did not pass')
    for file, expected in {**result['files'], **result['pixel_files']}.items():
        if sha(file) != expected:
            raise ValueError('T0 semantics input changed: ' + file)
    return result
