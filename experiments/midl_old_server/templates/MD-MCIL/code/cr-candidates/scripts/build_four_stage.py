#!/usr/bin/env python3
"""Create the approved 6/4/4/4 release; old data and frozen outputs are read-only.

Patient allocation precedes stage-dependent inclusion. Only legal training
labels enter stratification; dev/test are inherited exactly. Pixel caches are
protocol-independent, with new CXR caches generated from existing raw JPG only.
"""
from __future__ import annotations
import argparse, copy, hashlib, json, math, os, shutil, sys
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
import build_manifests as bm
from build_patient_splits import patient_weight_matrix
from build_release import sample_key
from remcil.data.manifest_dataset import decode_radiograph_uint8
from remcil.data.manifest_schema import validate_columns, validate_bit_widths
from remcil.data.splitting import FoldSpec, iterative_stratification
from remcil.protocol import ProtocolSpec

ORDER = ((0, 1, 2, 3, 4, 5), (6, 8, 9, 10), (7, 11, 13, 14), (12, 15, 16, 17))
BITS = ('global_target_vector', 'source_valid_label_mask', 'introduced_label_mask',
        'train_supervision_mask', 'shared_class_mask')
CACHE_COLUMNS = ('processed_path', 'processed_checksum', 'preprocessing_id', 'qc_status',
                 'hu_air_peak_qc', 'source_spacing_mm', 'body_extent_mm', 'body_box_air_fraction')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def reindex(frame, permutation):
    result = frame.copy()
    for column in BITS:
        result[column] = result[column].map(lambda s: ''.join(s[i] for i in permutation))
    return result


def assign_patients(frame, old, classes, shared, source):
    remaining = sorted(p for p, stage in old.items() if stage in ('T1', 'T2'))
    # Canonical, available candidate studies/scans, BEFORE any stage label filter.
    pool = frame[frame.patient_id.isin(remaining) & frame.exclusion_reason.eq('') &
                 ~frame.qc_status.isin(['file_absent', 'checksum_mismatch'])].copy()
    labels = [c for c in classes[6:] if source == 'native_3d' or c in shared]
    for c in labels:
        i = classes.index(c)
        pool[c] = [int(y[i]) if m[i] == '1' else np.nan
                   for y, m in zip(pool.global_target_vector, pool.source_valid_label_mask)]
    patients, names, weights = patient_weight_matrix(pool, 'patient_id', labels)
    lookup = dict(zip(patients, weights))
    # Include patients with no usable candidate: they keep an unambiguous stage,
    # even when they contribute no training samples after the introduced mask.
    result = iterative_stratification(remaining, names,
        [lookup.get(p, [0.] * len(names)) for p in remaining],
        [FoldSpec(s, 1/3) for s in ('T1', 'T2', 'T3')], seed=2027)
    assigned = dict(old)
    assigned.update(result.fold_of_unit)
    assert set(assigned) == set(old)
    assert all(assigned[p] == stage for p, stage in old.items() if stage not in ('T1', 'T2'))
    return assigned, {'strategy': 'existing deterministic patient iterative stratification; train-only positive and negative study/scan counts',
        'seed': 2027, 'remaining_train_patients': len(remaining), 'patients_per_fold': dict(result.units_per_fold),
        'label_weights': result.label_weight_per_fold, 'preserved_t0_patients': sum(s == 'T0' for s in old.values()),
        'heldout_membership_changed': False}


def stage_frame(frame, protocol, source, stage):
    result = frame[frame.benchmark_split.eq('train') & frame.stage_id.eq(stage)].copy()
    introduced, domain = bm.stage_masks(protocol, stage, source)
    result['introduced_label_mask'] = introduced
    result['train_supervision_mask'] = result.source_valid_label_mask.map(lambda s: bm.intersect_bits(s, domain))
    no_labels = result.train_supervision_mask.str.count('1').eq(0)
    result.loc[no_labels & result.exclusion_reason.eq(''), 'exclusion_reason'] = bm.NO_VALID_LABEL_REASON
    # Explicit availability exclusions after eligibility; retain other existing
    # selection reasons. Bad files can never become included by reassignment.
    for status in ('file_absent', 'checksum_mismatch'):
        bad = result.qc_status.eq(status) & result.exclusion_reason.eq('')
        result.loc[bad, 'exclusion_reason'] = status
    result.loc[result.exclusion_reason.ne(''), 'train_supervision_mask'] = '0' * 18
    return result


def support(frame, protocol, source, stage):
    f = frame[frame.exclusion_reason.eq('')]
    y = np.array([list(v) for v in f.global_target_vector]) == '1'
    m = np.array([list(v) for v in f.train_supervision_mask]) == '1'
    rows = []
    for c in next(s for s in protocol['stages'] if s['name'] == stage)['introduced_classes']:
        i = protocol['global_classes'].index(c)
        valid, positive, negative = m[:, i], y[:, i] & m[:, i], ~y[:, i] & m[:, i]
        rows.append({'stage': stage, 'source': source, 'class_id': i, 'class_name': c,
            'patients': f.patient_id.nunique(), 'samples': len(f), 'positive': int(positive.sum()),
            'negative': int(negative.sum()), 'unknown_or_unsupervised': int((~valid).sum()),
            'valid_patients': f.loc[valid, 'patient_id'].nunique(),
            'positive_patients': f.loc[positive, 'patient_id'].nunique(),
            'source_available': source == 'native_3d' or c in ('Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion','Consolidation')})
    return rows


def prepare(project, version):
    old_root = project / 'data/benchmark_v0.1.1'
    destination = project / 'data' / f'benchmark_v{version}'
    staging = destination.with_name(destination.name + '.building')
    if destination.exists() or staging.exists():
        raise FileExistsError('new release/staging already exists; never overwrite')
    staging.mkdir(); (staging / 'manifests').mkdir(); (staging / 'assignments').mkdir()
    original = json.loads((old_root / 'protocol.json').read_text())
    permutation = [i for group in ORDER for i in group]
    protocol = copy.deepcopy(original)
    protocol.update(protocol_id='md_mcil_4stage_v0.2', protocol_version='0.1.0')
    protocol['global_classes'] = [original['global_classes'][i] for i in permutation]
    shared = {'Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion','Consolidation'}
    protocol['stages'] = [{'name': f'T{k}', 'introduced_classes': [original['global_classes'][i] for i in ids],
        'supervised_classes_by_source': {'native_2d': [original['global_classes'][i] for i in ids if original['global_classes'][i] in shared],
                                        'native_3d': [original['global_classes'][i] for i in ids]}} for k, ids in enumerate(ORDER)]
    protocol['data_binding']['label_version'] = version
    protocol['data_binding']['manifest_sha256'] = {}
    mapping = yaml.safe_load((old_root / 'label_mapping.yaml').read_text())
    mapping['label_version'] = version
    mimic_root = project / 'source_data/mimic_cxr_jpg_2.1.0'
    metadata = project / 'source_data/ctrate_metadata'
    assignments = project / 'audit_workspace/wp4'
    defects = {**bm.read_defect_list(project/'audit_workspace/wp2/mimic_jpg_absent_paths.txt', 'file_absent'),
               **bm.read_defect_list(project/'audit_workspace/wp2/mimic_jpg_checksum_verify_mismatched_paths.txt', 'checksum_mismatch')}
    report = {'version': version, 'previous_release': str(old_root), 'cache_root': json.loads((old_root/'release_report.json').read_text())['cache_root'],
              'status': 'PREPARED_NOT_FROZEN', 'assignment': {}, 'cohorts': [], 'permutation_new_to_old': permutation}
    frames, supports, budget = {}, [], []
    for source, prefix, filename in [('native_2d','mimic','mimic_patient_stage_assignment.csv'), ('native_3d','ctrate','ctrate_patient_fold_assignment.csv')]:
        a = pd.read_csv(assignments/filename, dtype=str)
        old = dict(zip(a.iloc[:, 0], a.iloc[:, 1]))
        if source == 'native_2d':
            frame, excluded = bm.build_mimic_rows(mimic_root, protocol, mapping, old, defects)
            excluded.to_parquet(staging/'manifests/_ledger_mimic_no_frontal.parquet', index=False)
        else:
            frame = bm.build_ctrate_rows(metadata, protocol, mapping, old, 'deeca4d89e9f978d4d1bccd88a55071ddbb146bb')
        assigned, assignment_report = assign_patients(frame, old, protocol['global_classes'], shared, source)
        report['assignment'][source] = assignment_report
        pd.DataFrame(sorted(assigned.items()), columns=['patient_id','stage_or_fold']).to_csv(staging/'assignments'/filename, index=False)
        train = frame.benchmark_split.eq('train')
        frame.loc[train, 'stage_id'] = frame.loc[train,'patient_id'].map(assigned)
        assert frame.loc[train,'stage_id'].isin(['T0','T1','T2','T3']).all()
        for stage in ('T0','T1','T2','T3'):
            name = f'{prefix}_{stage.lower()}_train'
            f = stage_frame(frame, protocol, source, stage)
            if stage == 'T0':
                old_t0 = pd.read_parquet(old_root/'manifests'/f'{prefix}_t0_train.parquet')
                keep, old_keep = f[f.exclusion_reason.eq('')], old_t0[old_t0.exclusion_reason.eq('')]
                assert set(keep.raw_path) == set(old_keep.raw_path), 'T0 sample membership changed'
                expected = reindex(old_keep, permutation).set_index('raw_path').sort_index()
                actual = keep.set_index('raw_path').sort_index()
                assert actual[['global_target_vector','source_valid_label_mask','train_supervision_mask']].equals(expected[['global_target_vector','source_valid_label_mask','train_supervision_mask']])
            frames[name] = f
            supports.extend(support(f, protocol, source, stage))
            dev = reindex(pd.read_parquet(old_root/'manifests'/f'{prefix}_t0_dev.parquet'), permutation)
            dev['stage_id'] = stage; dev['introduced_label_mask'] = bm.stage_masks(protocol, stage, source)[0]
            frames[f'{prefix}_{stage.lower()}_dev'] = dev
        tests = ['mimic_silver_test','mimic_expert_test'] if source == 'native_2d' else ['ctrate_test']
        for name in tests:
            f = reindex(pd.read_parquet(old_root/'manifests'/(name+'.parquet')), permutation)
            f['stage_id'] = 'T3'; f['introduced_label_mask'] = bm.stage_masks(protocol, 'T3', source)[0]
            frames[name] = f
        print(source, 'patient allocation and selection completed', flush=True)
    for row in supports:
        if row['source_available'] and (row['positive'] == 0 or row['negative'] == 0):
            raise ValueError(f'unsupported training class: {row}')
    for stage in ('T0','T1','T2','T3'):
        sizes = {s: int(frames[f'{p}_{stage.lower()}_train'].exclusion_reason.eq('').sum()) for s,p in [('native_2d','mimic'),('native_3d','ctrate')]}
        steps = math.ceil(sizes['native_3d']/8)
        n = sizes['native_2d']; cycles, remainder = divmod(steps, math.ceil(n/32))
        exposures = {'native_2d': cycles*n + min(remainder*32,n), 'native_3d': sizes['native_3d']}
        budget.append({'stage': stage, 'samples': sizes, 'epochs': 10, 'steps_per_epoch': steps,
            'optimizer_steps': 10*steps, 'exposures_per_epoch': exposures,
            'total_exposures': {s:v*10 for s,v in exposures.items()},
            'exposures_per_sample_per_epoch': {s:exposures[s]/sizes[s] for s in sizes}})
    old_cache = Path(report['cache_root'])
    # Recover pixel/QC metadata solely by raw identity from the previous release.
    cache_lookup = {}
    for p in (old_root/'manifests').glob('*.parquet'):
        if p.name.startswith('_'): continue
        f = pd.read_parquet(p)
        for row in f[f.exclusion_reason.eq('')].to_dict('records'):
            cache_lookup[row['raw_path']] = {c:row.get(c,'') for c in CACHE_COLUMNS}
    for name, f in frames.items():
        f['benchmark_version'] = version; f['protocol_id'] = protocol['protocol_id']; f['label_version'] = version
        if 'body_box_air_fraction' not in f: f['body_box_air_fraction'] = ''
        for index, row in f[f.exclusion_reason.eq('')].iterrows():
            cached = cache_lookup.get(row.raw_path)
            if cached:
                for c, v in cached.items(): f.at[index,c] = v
            elif name.startswith('ctrate'):
                raise ValueError('unexpected new CT canonical scan: no frozen pixel binding')
        f.to_parquet(staging/'manifests'/(name+'.parquet'), index=False)
        inc = f[f.exclusion_reason.eq('')]
        report['cohorts'].append({'name':name,'rows':len(f),'included':len(inc),'patients':inc.patient_id.nunique(),
            'exclusions':f.loc[f.exclusion_reason.ne(''),'exclusion_reason'].value_counts().to_dict(),
            'new_cxr_cache_needed':int(inc.processed_path.eq('').sum())})
    config = {'version':version, 'output':str(destination),'previous_release':str(old_root),'mimic_root':str(mimic_root),
        'cache_root':str(old_cache), 'supplemental_cache_root':str(Path('@CACHE_ROOT@/releases')/f'benchmark_v{version}_additional'),
        'approval':'User explicitly authorized the four-stage 6/4/4/4 proposal and train-only patient redistribution on 2026-09-12.',
        'source_input_sha256': {str(p):digest(p) for p in [old_root/'protocol.json',old_root/'label_mapping.yaml',assignments/'mimic_patient_stage_assignment.csv',assignments/'ctrate_patient_fold_assignment.csv',
            project/'audit_workspace/wp2/mimic_jpg_absent_paths.txt',project/'audit_workspace/wp2/mimic_jpg_checksum_verify_mismatched_paths.txt']},
        'preprocessing_code_sha256': {str(ROOT/p):digest(ROOT/p) for p in ['src/remcil/data/manifest_dataset.py','src/remcil/data/volume_preprocess.py','scripts/wp7_convert_ct.py','preprocessing/mimic_2d_v1.yaml']}}
    write_json(staging/'protocol.json',protocol); write_json(staging/'build_config.json',config); write_json(staging/'release_report.json',report)
    write_json(staging/'training_support.json',supports); pd.DataFrame(supports).to_csv(staging/'training_support.csv',index=False)
    write_json(staging/'training_budget.json',{'seed':2027,'batch_size':{'native_2d':32,'native_3d':8},'anchor':'native_3d','stages':budget,'total_optimizer_steps':sum(b['optimizer_steps'] for b in budget)})
    (staging/'label_mapping.yaml').write_text(yaml.safe_dump(mapping,sort_keys=False))
    print(json.dumps({'prepared':str(staging),'support':supports,'budget':budget}),flush=True)


def bind(project, version):
    destination = project/'data'/f'benchmark_v{version}'; staging=destination.with_name(destination.name+'.building')
    if destination.exists(): raise FileExistsError('frozen release exists')
    config=json.loads((staging/'build_config.json').read_text()); protocol=json.loads((staging/'protocol.json').read_text()); report=json.loads((staging/'release_report.json').read_text())
    for group in ('source_input_sha256','preprocessing_code_sha256'):
        for p,h in config[group].items(): assert digest(p)==h,'build input changed during preparation'
    cache=Path(config['cache_root']); extra=Path(config['supplemental_cache_root']); extra.mkdir(parents=True,exist_ok=True)
    frames={p.stem:pd.read_parquet(p) for p in (staging/'manifests').glob('*.parquet') if not p.name.startswith('_')}
    missing={r.raw_path:str(r.study_id) for name,f in frames.items() if name.startswith('mimic') for r in f[f.exclusion_reason.eq('') & f.processed_path.eq('')].itertuples()}
    def convert(item):
        raw,study=item; source=Path(config['mimic_root'])/raw
        if not source.is_file(): raise FileNotFoundError('unexpected newly selected missing image: '+raw)
        key=sample_key('native_2d',study); path=extra/key[:2]/(key+'.npy');path.parent.mkdir(parents=True,exist_ok=True)
        if not path.exists():
            a=decode_radiograph_uint8(source,224)
            with path.with_suffix('.partial').open('xb') as handle: np.save(handle,a,allow_pickle=False)
            os.replace(path.with_suffix('.partial'),path)
        a=np.load(path,mmap_mode='r',allow_pickle=False); assert a.shape==(224,224) and a.dtype==np.uint8
        return raw,{'processed_path':str(path),'processed_checksum':digest(path),'preprocessing_id':protocol['data_binding']['preprocessing_version'],'qc_status':'ok','hu_air_peak_qc':'n/a'}
    new={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        for i,(raw,binding) in enumerate(pool.map(convert,sorted(missing.items())),1):
            new[raw]=binding
            if i%500==0:print('new CXR cache',i,'/',len(missing),flush=True)
    write_json(staging/'supplemental_cache_bindings.json',new)
    unique_paths={}; patients={}
    for name,f in frames.items():
        source='native_2d' if name.startswith('mimic') else 'native_3d'
        for idx,row in f[f.exclusion_reason.eq('')].iterrows():
            if not row.processed_path:
                for c,v in new[row.raw_path].items():f.at[idx,c]=v
            path=cache/str(f.at[idx,'processed_path'])
            if not path.is_file():raise FileNotFoundError(str(path))
            unique_paths[str(path)]=source
        included=f[f.exclusion_reason.eq('')]
        key='study_id' if source=='native_2d' else 'scan_id'
        assert not included[key].duplicated().any()
        patients[name]=set(included.patient_id.astype(str))
        validate_columns(list(f.columns)); validate_bit_widths(f.to_dict('records'),18)
        path=staging/'manifests'/(name+'.parquet');f.to_parquet(path,index=False)
        protocol['data_binding']['manifest_sha256'][name]=digest(path)
    import itertools
    for a,b in itertools.combinations(patients,2):
        if a.split('_')[0]!=b.split('_')[0]:continue
        if not a.endswith('_train') and not b.endswith('_train') and a.rsplit('_',1)[-1]==b.rsplit('_',1)[-1]:continue
        assert not patients[a]&patients[b], (a,b,'patient overlap')
    spec=ProtocolSpec.from_dict(protocol)
    report.update(status='BUILT_PENDING_QUALIFICATION',protocol_sha256=spec.protocol_sha256,unique_cached_samples=len(unique_paths),new_cxr_caches=len(new),
        pixel_dependency='Existing benchmark_v0.1.1 pixel cache is preserved and reused. Supplemental CXR paths are absolute and independently versioned.',
        hash_policy='Small config/manifests hashed once; existing pixel checksums inherited, new CXR caches hashed at creation; no raw corpus rehash.')
    write_json(staging/'protocol.json',protocol);write_json(staging/'release_report.json',report)
    pd.DataFrame([{'path':p,'source':s,'bytes':Path(p).stat().st_size} for p,s in sorted(unique_paths.items())]).to_csv(staging/'input_file_inventory.csv',index=False)
    for p in (ROOT/'preprocessing').glob('*.yaml'):shutil.copyfile(p,staging/p.name)
    write_json(staging/'ct_preprocessing.json',{'name':'body_iso','isotropic_mm':None,'crop_to_body':True,'shape':[112,112,112],
        'description':'Affine orientation to S,A,R; HU handling; label-free body bounding-box crop then resize to fixed grid; no fixed physical spacing resampling.',
        'source_code_sha256':config['preprocessing_code_sha256']})
    (staging/'README.md').write_text('# MD-MCIL benchmark '+version+'\n\nFour stages from scratch: 6/4/4/4 classes; shared disease global outputs are synchronized across native 2D/3D sources.\n\nOriginal T0 patients/samples and all dev/silver-test objects are preserved. Remaining train patients are assigned by deterministic train-only positive/negative-count stratification before introduced-only sample filtering. See assignments, training_support and training_budget. Unknown/uncertain semantics, frontal/reconstruction selection and pixel geometry are unchanged.\n\nExisting v0.1.1 pixel caches remain dependencies and must be kept; supplemental CXR caches are versioned separately. No new data download. Known absent/truncated files are excluded under the new assignment and counted by stage. Expert test is auxiliary only; its prior semantic mapping limitation remains.\n\nTen CT-anchor epochs do not imply ten CXR traversals. Four/three-stage comparisons also change class grouping and source exposures. Formal results require a separate clean code and run freeze.\n')
    os.rename(staging,destination)
    print(json.dumps({'release':str(destination),'protocol_sha256':spec.protocol_sha256,'new_cxr_caches':len(new)}),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--project',type=Path,required=True);p.add_argument('--version',default='0.2.0');p.add_argument('--phase',choices=['prepare','bind'],required=True);a=p.parse_args()
    (prepare if a.phase=='prepare' else bind)(a.project,a.version)
