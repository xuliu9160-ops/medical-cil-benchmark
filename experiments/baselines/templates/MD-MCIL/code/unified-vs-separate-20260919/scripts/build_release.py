#!/usr/bin/env python3
"""Build an immutable release from frozen membership and completed cache journals.

Never reruns selection or image conversion. Existing pilot cache files are pinned
with independent hard links (small cross-filesystem inputs are copied); removing
a pilot directory cannot remove this release's links. Old files are not changed.
"""
from __future__ import annotations
import argparse, collections, copy, errno, hashlib, importlib.util, itertools, json, os, shutil, subprocess, sys, uuid
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from remcil.data.expert_labels import apply_expert_labels
from remcil.data.qc_instrument import air_peak_state
from remcil.data.manifest_schema import validate_columns, validate_bit_widths
from remcil.protocol import ProtocolSpec


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def sample_key(source, key):
    return hashlib.sha256(('MD-MCIL-pilot-v1:' + source + ':' + str(key)).encode()).hexdigest()


def json_write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def adopt_cache(record, source, cache_root, expected_pipeline):
    field = 'preprocessing_code_sha256' if source == 'native_2d' else 'pipeline_code_sha256'
    if record[field] != expected_pipeline:
        raise ValueError('cache pipeline differs from the verified pixel pipeline')
    original = Path(record['path'])
    if not original.is_file():
        raise ValueError('logged cache file is absent')
    relative = Path(source) / record['sample_id'][:2] / (record['sample_id'] + '.npy')
    destination = cache_root / relative
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if not os.path.samefile(original, destination) and digest(destination) != record['checksum']:
            raise ValueError('existing pinned cache does not match the binding')
        kind = 'previously_pinned'
    else:
        try:
            os.link(original, destination)
            kind = 'hardlink'
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            # Only the nine prepared CXR images live on the other filesystem.
            if source != 'native_2d':
                raise ValueError('CT cache must remain local; refusing an unexpected bulk copy') from error
            shutil.copyfile(original, destination)
            if digest(destination) != record['checksum']:
                raise ValueError('copied cache checksum mismatch')
            kind = 'copy'
    if destination.stat().st_size != original.stat().st_size:
        raise ValueError('cache size mismatch')
    # Header inspection does not read image payload or recompute raw hashes.
    array = np.load(destination, mmap_mode='r', allow_pickle=False)
    shape = (224, 224) if source == 'native_2d' else (112, 112, 112)
    dtype = np.dtype('uint8') if source == 'native_2d' else np.dtype('int16')
    if array.shape != shape or array.dtype != dtype:
        raise ValueError(f'cache tensor contract differs: {array.shape}, {array.dtype}')
    return str(relative), {'sample_id': record['sample_id'], 'source': source, 'original_path': str(original),
                           'path': str(destination), 'checksum': record['checksum'], 'bytes': destination.stat().st_size,
                           'adoption': kind, 'pixel_pipeline_sha256': expected_pipeline}


def build(config_path):
    config = json.loads(Path(config_path).read_text())
    if not config.get('approval', {}).get('approved_changes'):
        raise ValueError('release changes require recorded user approval')
    output = Path(config['output'])
    if output.exists():
        raise FileExistsError('release already exists; never overwrite it')
    source_dir = Path(config['source_manifest_dir']); cache_root = Path(config['cache_root'])
    protocol = json.loads((ROOT / config['protocol']).read_text()); old_protocol = copy.deepcopy(protocol)
    mapping = yaml.safe_load((ROOT / config['label_mapping']).read_text())
    label_version = config['version']; preprocess = 'md_mcil_bound_pixels_v0.1.1'
    temp = output.with_name(output.name + '.building_' + uuid.uuid4().hex[:8]); temp.mkdir(parents=True)
    (temp / 'manifests').mkdir(); cache_root.mkdir(parents=True, exist_ok=True)
    module_spec = importlib.util.spec_from_file_location('backfill', ROOT / 'scripts/wp7_backfill_manifests.py')
    backfill = importlib.util.module_from_spec(module_spec); module_spec.loader.exec_module(backfill)
    bindings = {}
    for source, path in config['bindings'].items():
        records = {}
        for line in Path(path).open():
            record = json.loads(line); previous = records.get(record['sample_id'])
            if previous and previous['checksum'] != record['checksum']:
                raise ValueError('conflicting consumed cache checksums')
            records[record['sample_id']] = record
        bindings[source] = records
    for record in json.loads(Path(config['supplemental_2d']).read_text())['records']:
        bindings['native_2d'][record['sample_id']] = record
    qc = {}
    for path in config['ct_journals']:
        for line in Path(path).open():
            record = json.loads(line)
            if not record.get('processed_checksum'): continue
            state = air_peak_state(record['hu_air_peak_qc'], record.get('air_peak_as_stored'))
            if state not in ['pass', 'fail']:
                raise ValueError('CT QC instrument is not resolved; do not relabel as usable')
            record['hu_air_peak_qc'] = state
            qc[(record['reconstruction_id'], record['processed_checksum'])] = record
    report = {'builder_git_commit': subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),
              'build_config_sha256': digest(config_path), 'command': sys.argv, 'version': config['version'], 'previous_release': str(source_dir.parent), 'approval': config['approval'],
              'cache_root': str(cache_root), 'pipeline_sha256': config['pipeline_sha256'], 'cohorts': [], 'expert_delta': {},
              'hash_policy': 'Frozen small manifests; reused completed conversion/consumption checksums. Header/size checks on pinned caches; loader verifies payload when read. No raw-image corpus hashes.'}
    pinned = {}; patients = {}; qc_counts = collections.Counter()
    with (temp / 'adopted_cache.jsonl').open('x') as adopted, (temp / 'ct_qc.jsonl').open('x') as qc_out:
        for name, old_hash in old_protocol['data_binding']['manifest_sha256'].items():
            path = source_dir / (name + '.parquet')
            if digest(path) != old_hash: raise ValueError('original manifest changed since freeze')
            before = pd.read_parquet(path); after = before.copy(); originally_included = before.exclusion_reason.eq('')
            after['benchmark_version'] = config['version']; after['label_version'] = label_version
            source = 'native_2d' if name.startswith('mimic_') else 'native_3d'
            if name == 'mimic_expert_test':
                after = apply_expert_labels(after, Path(config['mimic_root']) / mapping['mimic_cxr_jpg']['expert_labels']['file'],
                                            mapping, protocol['global_classes'], label_version=label_version)
                def bits(frame, column): return np.array([list(s) for s in frame.loc[originally_included, column]])
                report['expert_delta'] = {'included_samples': int(originally_included.sum()),
                    'target_bits': int((bits(before, 'global_target_vector') != bits(after, 'global_target_vector')).sum()),
                    'mask_bits': int((bits(before, 'source_valid_label_mask') != bits(after, 'source_valid_label_mask')).sum()),
                    'all_rows': len(after), 'all_rows_target_bits': sum(sum(x!=y for x,y in zip(a,b)) for a,b in zip(before.global_target_vector,after.global_target_vector)),
                    'all_rows_mask_bits': sum(sum(x!=y for x,y in zip(a,b)) for a,b in zip(before.source_valid_label_mask,after.source_valid_label_mask))}
                if [report['expert_delta'][k] for k in ['included_samples','target_bits','mask_bits']] != [596,187,195]:
                    raise ValueError('expert correction differs from approved proposal')
            missing = originally_included & before.qc_status.eq('file_absent')
            if int(missing.sum()) != config['excluded_missing_train'].get(name, 0):
                raise ValueError('missing sample set differs from the approved ten CXR rows')
            for row in before.loc[missing].itertuples():
                if (Path(config['mimic_root']) / row.raw_path).exists():
                    raise ValueError('a previously missing file has returned; review exclusion instead of silently dropping it')
            after.loc[missing, 'exclusion_reason'] = 'file_absent'
            after.loc[missing, 'train_supervision_mask'] = '0' * len(protocol['global_classes'])
            for index, row in after.loc[after.exclusion_reason.eq('')].iterrows():
                key = sample_key(source, row.study_id if source == 'native_2d' else row.scan_id)
                record = bindings[source].get(key)
                if record is None: raise ValueError('included sample has no completed cache binding')
                if key not in pinned:
                    relative, adopted_record = adopt_cache(record, source, cache_root, config['pipeline_sha256'][source])
                    pinned[key] = relative
                    adopted.write(json.dumps(adopted_record) + '\n')
                    if source == 'native_3d':
                        q = qc.get((str(row.reconstruction_id), record['checksum']))
                        if q is None: raise ValueError('CT cache lacks matching reconstruction/QC evidence')
                        qc_out.write(json.dumps({'sample_id': key, **q}, allow_nan=False) + '\n')
                after.at[index, 'processed_path'] = pinned[key]
                after.at[index, 'processed_checksum'] = record['checksum']
                after.at[index, 'preprocessing_id'] = preprocess
                if source == 'native_2d':
                    after.at[index, 'qc_status'] = 'ok'; after.at[index, 'hu_air_peak_qc'] = 'n/a'
                else:
                    q = qc[(str(row.reconstruction_id), record['checksum'])]
                    after.at[index, 'qc_status'] = backfill.qc_status_for(q, str(row.qc_status))
                    for column in ['hu_air_peak_qc', 'source_spacing_mm', 'body_extent_mm', 'body_box_air_fraction']:
                        after.at[index, column] = str(q[column])
            included = after.loc[after.exclusion_reason.eq('')]; patients[name] = set(included.patient_id.astype(str))
            unchanged = ['patient_id','study_id','dicom_id','scan_id','reconstruction_id','raw_path','official_split','benchmark_split',
                         'stage_id','introduced_label_mask','shared_class_mask','selected_view','selected_reconstruction']
            if not after[unchanged].equals(before[unchanged]): raise ValueError('selection/protocol identity changed')
            if name != 'mimic_expert_test' and not after[['global_target_vector','source_valid_label_mask']].equals(before[['global_target_vector','source_valid_label_mask']]):
                raise ValueError('unauthorized label change')
            validate_columns(list(after.columns)); validate_bit_widths(after.to_dict('records'), len(protocol['global_classes']))
            destination = temp / 'manifests' / (name + '.parquet'); after.to_parquet(destination, index=False)
            protocol['data_binding']['manifest_sha256'][name] = digest(destination)
            qc_counts.update(included.qc_status)
            report['cohorts'].append({'name': name, 'rows': len(after), 'included': len(included), 'patients': len(patients[name]),
                'new_exclusions': int(missing.sum()), 'qc_status': included.qc_status.value_counts().to_dict(),
                'manifest_sha256': protocol['data_binding']['manifest_sha256'][name]})
            print(name, 'included', len(included), 'pinned_unique', len(pinned), flush=True)
    for a,b in itertools.combinations(patients,2):
        if a.split('_')[0] != b.split('_')[0]: continue
        if a.rsplit('_',1)[-1] == b.rsplit('_',1)[-1] and not a.endswith('_train'): continue
        if patients[a] & patients[b]: raise ValueError('patient leakage introduced')
    for p in source_dir.glob('_ledger_*'):
        if p.is_file(): shutil.copyfile(p, temp / 'manifests' / p.name)
    protocol['protocol_version'] = '0.2.1'
    protocol['data_binding']['preprocessing_version'] = preprocess
    protocol['data_binding']['label_version'] = label_version
    # Ontology, stage order, current stream, loss weighting are inherited exactly.
    for key in ['global_classes','stages','source_sampling','sources','supervision_policy']:
        if protocol[key] != old_protocol[key]: raise ValueError('scientific protocol changed')
    spec = ProtocolSpec.from_dict(protocol)
    report.update(unique_cached_samples=len(pinned), protocol_sha256=spec.protocol_sha256, status='BUILT_PENDING_FINAL_QUALIFICATION')
    json_write(temp / 'protocol.json', protocol); json_write(temp / 'release_report.json', report); json_write(temp / 'build_config.json', config)
    mapping['label_version'] = label_version
    (temp / 'label_mapping.yaml').write_text(yaml.safe_dump(mapping, sort_keys=False))
    for p in (ROOT / 'preprocessing').glob('*.yaml'): shutil.copyfile(p, temp / p.name)
    (temp / 'README.md').write_text('# benchmark_v0.1.1\n\nSame frozen ontology, stages, patients and canonical reconstructions as v0.1.0. Expert annotations now come from the declared expert CSV. Ten absent training CXR rows are retained as explicit exclusions, as approved 2026-09-09.\n\nCompleted 2D/3D cache pixels are reused without conversion or normalization changes. Independent cache hard links pin inputs outside pilot output directories. CT advisory QC flags and geometry measurements are retained; advisory does not mean exclusion. Original raw data are unchanged. See release_report.json, build_config.json, ct_qc.jsonl and adopted_cache.jsonl.\n\nThis data build alone does not authorize a formal run: clean code, final qualification and release freeze are separately required.\n')
    os.rename(temp, output)
    print(json.dumps({'release': str(output), 'samples': len(pinned), 'expert_delta': report['expert_delta']}), flush=True)

if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__); parser.add_argument('--config',required=True,type=Path)
    build(parser.parse_args().config)
