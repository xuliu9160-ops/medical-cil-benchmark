#!/usr/bin/env python3
"""Compile authorized exposure and delayed-supervision releases without reselection."""
import argparse,copy,hashlib,json,shutil
from pathlib import Path
import numpy as np
import pandas as pd
from remcil.protocol import ProtocolSpec
from remcil.compensation.visibility import first_open
from remcil.data.exposure import exposure_counts
from remcil.training.runner import _write_json

PREFIX={'native_2d':'mimic','native_3d':'ctrate'}


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def included(frame):return frame[frame.exclusion_reason.fillna('').eq('')].copy()


def support(f,spec,stage,source,split):
    y=np.array([list(v) for v in f.global_target_vector])=='1'
    valid=np.array([list(v) for v in f.source_valid_label_mask])=='1'
    rows=[]
    for c in spec.supervised_class_indices(stage,source):
        pos=valid[:,c]&y[:,c];neg=valid[:,c]&~y[:,c]
        rows.append(dict(stage=stage,source=source,split=split,class_id=c,class_name=spec.global_classes[c],
                         samples=len(f),patients=int(f.patient_id.nunique()),positive=int(pos.sum()),negative=int(neg.sum()),
                         unknown=int((~valid[:,c]).sum()),positive_patients=int(f.loc[pos,'patient_id'].nunique()),
                         negative_patients=int(f.loc[neg,'patient_id'].nunique())))
    return rows


def build(project,kind):
    base=project/'data/benchmark_v0.2.0'
    out=project/f'data/benchmark_v0.3.0_{kind}'
    if out.exists():
        raise FileExistsError(f'{out} already exists; verify/reuse, never overwrite')
    out.mkdir();(out/'manifests').mkdir()
    original=json.loads((base/'protocol.json').read_text())
    protocol=copy.deepcopy(original)
    protocol.update(protocol_id=f'md_mcil_p_{kind}_v0.3',protocol_version='0.1.0')
    if kind=='delayed':
        protocol['supervision_policy']='source_first_open'
        stages=protocol['stages']
        assert original['global_classes'][1]=='Cardiomegaly' and original['global_classes'][6]=='Atelectasis'
        stages[0]['supervised_classes_by_source']['native_2d'].remove('Cardiomegaly')
        stages[1]['supervised_classes_by_source']['native_2d'].append('Cardiomegaly')
        stages[1]['supervised_classes_by_source']['native_3d'].remove('Atelectasis')
        stages[2]['supervised_classes_by_source']['native_3d'].append('Atelectasis')
    else:
        protocol['source_sampling']['exposure_by_stage']={f'T{t}':{'native_2d':r,'native_3d':1-r} for t,r in enumerate((.5,.25,.75,.5))}
    preliminary=ProtocolSpec.from_dict(protocol)
    cohorts={};supports=[];exclusions=[];bindings={};zero_rows={}
    for name,digest in original['data_binding']['manifest_sha256'].items():
        src=base/'manifests'/f'{name}.parquet'
        if sha(src)!=digest:raise ValueError(f'base manifest hash mismatch {name}')
        target=out/'manifests'/src.name
        frame=pd.read_parquet(src)
        if name.endswith('_train') and kind=='delayed':
            source='native_2d' if name.startswith('mimic') else 'native_3d'
            stage=name.split('_')[1].upper()
            opening=preliminary.stage_supervision_mask(stage,source)
            frame['train_supervision_mask']=[''.join('1' if bit=='1' and opening[c] and reason=='' else '0' for c,bit in enumerate(mask))
                                             for mask,reason in zip(frame.source_valid_label_mask,frame.exclusion_reason.fillna(''))]
            frame['protocol_id']=protocol['protocol_id']
            frame['benchmark_version']='0.3.0-delayed'
            frame.to_parquet(target,index=False)
        else:
            shutil.copyfile(src,target)
        bindings[name]=sha(target)
        selected=included(frame);cohorts[name]=selected
        if name.endswith('_train'):
            original_selected=included(pd.read_parquet(src))
            unchanged=['patient_id','study_id','scan_id','raw_path','processed_path','processed_checksum','global_target_vector','source_valid_label_mask']
            if not selected[unchanged].equals(original_selected[unchanged]):raise ValueError('patient/sample/pixel/label selection changed')
            zero_rows[name]=int(selected.train_supervision_mask.str.count('1').eq(0).sum())
            if selected.qc_status.isin(['file_absent','checksum_mismatch']).any():raise ValueError('known damaged input selected')
            for reason,n in frame.exclusion_reason.value_counts().items():
                if reason:exclusions.append({'manifest':name,'reason':reason,'rows':int(n)})
    protocol['data_binding']['manifest_sha256']=bindings
    spec=ProtocolSpec.from_dict(protocol)
    budget=[];isolation=[]
    for source,prefix in PREFIX.items():
        groups={t:set(cohorts[f'{prefix}_{t.lower()}_train'].patient_id.astype(str)) for t in spec.stage_names}
        groups['dev']=set(cohorts[f'{prefix}_t0_dev'].patient_id.astype(str))
        testname='mimic_silver_test' if source=='native_2d' else 'ctrate_test'
        groups['test']=set(cohorts[testname].patient_id.astype(str))
        for i,(a,x) in enumerate(groups.items()):
            for b,y in list(groups.items())[i+1:]:
                overlap=len(x&y);isolation.append({'source':source,'left':a,'right':b,'intersection':overlap})
                if overlap:raise ValueError('patient overlap')
        paths=[]
        for stage in spec.stage_names:
            f=cohorts[f'{prefix}_{stage.lower()}_train'];paths.extend(f.raw_path)
            obj='study_id' if source=='native_2d' else 'scan_id'
            if f[obj].duplicated().any():raise ValueError('duplicate study/scan reconstruction')
            allowed=spec.stage_supervision_mask(stage,source)
            expected=[''.join('1' if bit=='1' and allowed[c] else '0' for c,bit in enumerate(mask)) for mask in f.source_valid_label_mask]
            if expected!=list(f.train_supervision_mask):raise ValueError('tau/current mask mismatch')
            for split,frame in [('train',f),('dev',cohorts[f'{prefix}_{stage.lower()}_dev']),('test',cohorts[testname])]:
                supports.extend(support(frame,spec,stage,source,split))
        if len(paths)!=len(set(paths)):raise ValueError('image crosses training stages')
    for row in supports:
        if row['positive']==0 or row['negative']==0:raise ValueError(f'missing polarity {row}')
    old_budget=json.loads((base/'training_budget.json').read_text())
    for old in old_budget['stages']:
        stage=old['stage'];sizes=old['samples']
        if kind=='exposure':
            counts=exposure_counts(spec,stage,sizes,old_budget['batch_size'])
            exposures={g:sum(row[g] for row in counts) for g in spec.source_names}
            assert len(counts)==old['steps_per_epoch'] and sum(exposures.values())==sum(old['exposures_per_epoch'].values())
        else:exposures=old['exposures_per_epoch']
        budget.append({**old,'exposures_per_epoch':exposures,'total_exposures':{g:n*10 for g,n in exposures.items()},
                       'patients':{g:int(cohorts[f'{PREFIX[g]}_{stage.lower()}_train'].patient_id.nunique()) for g in spec.source_names},
                       'actual_cxr_fraction':exposures['native_2d']/sum(exposures.values()),
                       'exposures_per_sample_per_epoch':{g:n/sizes[g] for g,n in exposures.items()}})
    for name in ['label_mapping.yaml','ct_preprocessing.json','mimic_2d_v1.yaml','input_file_inventory.csv']:
        shutil.copyfile(base/name,out/name)
    shutil.copytree(base/'assignments',out/'assignments')
    _write_json(out/'protocol.json',protocol)
    _write_json(out/'training_budget.json',{**old_budget,'anchor':'original CT-anchor update counts; changed source sample counts' if kind=='exposure' else old_budget['anchor'], 'stages':budget})
    pd.DataFrame(supports).to_csv(out/'cell_support.csv',index=False)
    pd.DataFrame(exclusions).to_csv(out/'exclusions.csv',index=False)
    pd.DataFrame([{'class_id':c,'class_name':spec.global_classes[c],'source':g,'tau':t} for (c,g),t in first_open(spec).items()]).to_csv(out/'opening.csv',index=False)
    _write_json(out/'validation.json',{'status':'PASS','patient_intersections':isolation,'unmodified_training_pool':True,
                    'unmodified_dev_test_objects_and_labels':True,'zero_current_mask_retained_rows':zero_rows,
                    'known_missing_or_corrupt_selected':0,'paths_validation':'identical bound pixels to completed v0.2.0 formal suite; no new images selected',
                    'raw_hash_rescan':False,'support_all_open_cells_bipolar':True,'new_patient_assignments':0})
    _write_json(out/'freeze.json',{'status':'FROZEN','base':str(base),'base_protocol_sha256':ProtocolSpec.from_json(base/'protocol.json').protocol_sha256,
                    'protocol_sha256':spec.protocol_sha256,'files':{str(p.relative_to(out)):sha(p) for p in out.rglob('*') if p.is_file()},
                    'decision_basis':'user-specified design and training support; no test performance selection',
                    'evaluation':{'AP':'non-interpolated AP; both polarities required','AUROC':'rank statistic with ties',
                                  'macro':'within global disease equal valid declared sources, then disease mean',
                                  'F_main':'F_cell' if kind=='delayed' else 'signed previous best minus current, old-class mean',
                                  'BWT_main':'BWT_cell' if kind=='delayed' else 'previous-introduction-stage equal mean',
                                  'early_unsupervised_source_evaluation':'transfer, not forgetting' if kind=='delayed' else None}})
    (out/'README.md').write_text(f'''# P-{kind.title()} v0.3.0

Compiled from frozen v0.2.0. Patient assignments, selected native CXR/CT objects,
original valid labels, preprocessing and fixed dev/silver-test cohorts are unchanged.
No excluded row is newly included. Zero-current-mask CXR rows in P-Delayed remain
in the original pool, contribute no label gradient, and are counted explicitly.

P-Exposure preserves each original update's TOTAL current sample count, including
short tails. Prefix rounding allocates source counts at 50/50,25/75,75/25,50/50.
Current source losses retain the original valid-label normalization within each
source, combined using the ACTUAL sample fractions. Current-source microbatches
use activation recomputation to preserve one optimizer update without a large CT
graph. Historical replay and CR probes/statistics are counted separately.

P-Delayed retains the original 32/8 source batches and 0.5/0.5 loss weights.
Its policy is source_first_open, NOT strict global introduced_only. See opening.csv.
LwF distills only previously supervised source cells; DER++ stores only source-
visible historical logits. ER never backfills labels. EWC/MAS remain unchanged.

CT body_iso is body-box resizing to a fixed 112 cubed grid, not fixed physical
spacing resampling. No new imaging data, patient movement, or label imputation.
''')
    print(json.dumps({'kind':kind,'release':str(out),'protocol_sha256':spec.protocol_sha256,'budget':budget,'zero_masks':zero_rows}))
    return out

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--kind',choices=['exposure','delayed'],required=True)
    a=parser.parse_args();build(a.project,a.kind)
