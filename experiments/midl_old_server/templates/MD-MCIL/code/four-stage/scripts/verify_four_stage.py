#!/usr/bin/env python3
"""Change-driven four-stage cross-release and raw-label checks; no raw image hashing."""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from build_four_stage import ORDER, reindex
from remcil.protocol import ProtocolSpec


def verify(project, output):
    if output.exists():raise FileExistsError('verification output already exists')
    root=project/'data/benchmark_v0.2.0';old=project/'data/benchmark_v0.1.1'
    spec=ProtocolSpec.from_json(root/'protocol.json')
    permutation=[i for ids in ORDER for i in ids]
    assert [spec.cumulative_head_size(s) for s in spec.stage_names]==[6,10,14,18]
    expected=['Lung Opacity','Cardiomegaly','Lung Nodule','Medical Material','Pericardial Effusion','Bronchiectasis',
              'Atelectasis','Arterial Wall Calcification','Hiatal Hernia','Mosaic Attenuation Pattern','Pleural Effusion',
              'Interlobular Septal Thickening','Coronary Artery Wall Calcification','Lymphadenopathy','Consolidation',
              'Emphysema','Pulmonary Fibrotic Sequela','Peribronchial Thickening']
    assert list(spec.global_classes)==expected
    labels=pd.read_csv(project/'source_data/mimic_cxr_jpg_2.1.0/mimic-cxr-2.0.0-chexpert.csv.gz',dtype={'study_id':str}).set_index('study_id')
    defects=set()
    for file in ['mimic_jpg_absent_paths.txt','mimic_jpg_checksum_verify_mismatched_paths.txt']:
        defects.update((project/'audit_workspace/wp2'/file).read_text().splitlines())
    checks=[];source_counts={};all_mimic=[];all_ct=[]
    for source,prefix,key,assignment in [('native_2d','mimic','study_id','mimic_patient_stage_assignment.csv'),('native_3d','ctrate','scan_id','ctrate_patient_fold_assignment.csv')]:
        a=pd.read_csv(project/'audit_workspace/wp4'/assignment,dtype=str);b=pd.read_csv(root/'assignments'/assignment,dtype=str)
        a=dict(zip(a.iloc[:,0],a.iloc[:,1]));b=dict(zip(b.iloc[:,0],b.iloc[:,1]));assert set(a)==set(b)
        assert all(b[p]==v for p,v in a.items() if v not in ['T1','T2'])
        assert all(b[p] in ['T1','T2','T3'] for p,v in a.items() if v in ['T1','T2'])
        old_train=[];new_train=[]
        for stage in ['T0','T1','T2']:
            f=pd.read_parquet(old/'manifests'/f'{prefix}_{stage.lower()}_train.parquet');old_train.append(f[f.exclusion_reason.eq('')])
        for stage in spec.stage_names:
            f=pd.read_parquet(root/'manifests'/f'{prefix}_{stage.lower()}_train.parquet');f=f[f.exclusion_reason.eq('')]
            assert f.patient_id.map(b).eq(stage).all()
            assert not set(f.raw_path)&defects
            new_train.append(f)
            source_counts[source,stage]={'patients':f.patient_id.nunique(),'samples':len(f)}
            if source=='native_2d':all_mimic.append(f)
            else:all_ct.append(f)
        o=reindex(pd.concat(old_train),permutation).set_index('raw_path').sort_index()
        n=pd.concat(new_train).set_index('raw_path').sort_index()
        assert not n.index.duplicated().any() and not n[key].duplicated().any()
        if source=='native_3d':assert set(o.index)==set(n.index),'CT scan membership changed'
        overlap=sorted(set(o.index)&set(n.index))
        columns=['patient_id',key,'global_target_vector','source_valid_label_mask','processed_path','processed_checksum','selected_view','selected_reconstruction']
        assert o.loc[overlap,columns].equals(n.loc[overlap,columns])
        assert set(old_train[0].raw_path)==set(new_train[0].raw_path)
        checks.append({'source':source,'T0_membership_unchanged':True,'old_overlap_labels_pixels_unchanged':len(overlap),'train_patients_disjoint':True})
        for stage in spec.stage_names:
            a0=reindex(pd.read_parquet(old/'manifests'/f'{prefix}_t0_dev.parquet'),permutation)
            b0=pd.read_parquet(root/'manifests'/f'{prefix}_{stage.lower()}_dev.parquet')
            cols=['raw_path','exclusion_reason',*columns]
            assert a0[cols].equals(b0[cols])
        test_names=['mimic_silver_test','mimic_expert_test'] if prefix=='mimic' else ['ctrate_test']
        for name in test_names:
            a0=reindex(pd.read_parquet(old/'manifests'/(name+'.parquet')),permutation);b0=pd.read_parquet(root/'manifests'/(name+'.parquet'))
            assert a0[['raw_path','exclusion_reason',*columns]].equals(b0[['raw_path','exclusion_reason',*columns]])
    f=pd.concat(all_mimic);truth=labels.reindex(index=f.study_id.astype(str),columns=expected)
    assert np.array_equal(truth.eq(1).to_numpy(),np.array([list(v) for v in f.global_target_vector])=='1')
    assert np.array_equal(truth.isin([0,1]).to_numpy(),np.array([list(v) for v in f.source_valid_label_mask])=='1')
    budget=json.loads((root/'training_budget.json').read_text())
    assert budget['total_optimizer_steps']==27170
    supports=json.loads((root/'training_support.json').read_text())
    assert all(r['positive']>=200 and r['negative']>=20 for r in supports if r['source_available'])
    result={'status':'PASS','protocol_sha256':spec.protocol_sha256,'checks':checks,'head_widths':[6,10,14,18],
        'heldout_objects_labels_masks_pixels_unchanged':True,'train_cxr_raw_label_rows_matched':len(f),'known_bad_files_included':0,
        'current_only_mask':'verified independently by Gate A','support_min_positive':min(r['positive'] for r in supports if r['source_available']),
        'source_counts':{f'{s}/{t}':v for (s,t),v in source_counts.items()},'total_optimizer_steps':27170}
    output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();verify(a.project,a.output)
