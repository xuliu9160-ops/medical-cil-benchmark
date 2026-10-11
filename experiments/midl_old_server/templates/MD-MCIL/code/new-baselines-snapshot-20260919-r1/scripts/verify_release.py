#!/usr/bin/env python3
"""Verify a versioned data release without hashing the raw image corpus."""
import argparse, hashlib, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from remcil.protocol import ProtocolSpec
from remcil.training.manifest_provider import ManifestDataProvider


def verify(root, output):
    protocol=json.loads((root/'protocol.json').read_text());spec=ProtocolSpec.from_dict(protocol)
    release=json.loads((root/'release_report.json').read_text());cache=Path(release['cache_root']);classes=protocol['global_classes']
    build=json.loads((root/'build_config.json').read_text());patients={};cohorts=[];sampled=set();pixel_checks=[]
    for name,expected in protocol['data_binding']['manifest_sha256'].items():
        path=root/'manifests'/(name+'.parquet');assert hashlib.sha256(path.read_bytes()).hexdigest()==expected
        all_rows=pd.read_parquet(path);f=all_rows.loc[all_rows.exclusion_reason.eq('')];source='native_2d' if name.startswith('mimic') else 'native_3d'
        y=np.array([list(v) for v in f.global_target_vector])=='1';m=np.array([list(v) for v in f.source_valid_label_mask])=='1';supervision=np.array([list(v) for v in f.train_supervision_mask])=='1'
        expected_mask=np.zeros_like(m)
        if name.endswith('_train'):
            stage=next(s for s in protocol['stages'] if s['name'].lower() in name)
            current=np.array([c in stage['supervised_classes_by_source'][source] for c in classes]);expected_mask=m&current
        assert np.array_equal(supervision,expected_mask)
        supported={c for s in protocol['stages'] for c in s['supervised_classes_by_source'][source]}
        assert not m[:,[i for i,c in enumerate(classes) if c not in supported]].any()
        key='study_id' if source=='native_2d' else 'scan_id';assert not f[key].duplicated().any()
        if source=='native_3d':assert not f.reconstruction_id.duplicated().any()
        patients[name]=set(f.patient_id.astype(str))
        for index in sorted(set([0,len(f)//2,len(f)-1])):
            row=f.iloc[index];path=cache/row.processed_path
            if str(path) in sampled:continue
            sampled.add(str(path));a=np.load(path,allow_pickle=False)
            assert hashlib.sha256(path.read_bytes()).hexdigest()==row.processed_checksum
            assert np.isfinite(a).all()
            pixel_checks.append({'cohort':name,'sample_id':hashlib.sha256((source+':'+str(row[key])).encode()).hexdigest(),'shape':list(a.shape),'dtype':str(a.dtype),'minimum':float(a.min()),'maximum':float(a.max()),'source_valid':row.source_valid_label_mask,'introduced':row.introduced_label_mask,'supervised':row.train_supervision_mask})
        cohorts.append({'name':name,'all_rows':len(all_rows),'included':len(f),'patients':len(patients[name]),'excluded':int(all_rows.exclusion_reason.ne('').sum()),'counts':[{'class_id':i,'positive':int((y[:,i]&m[:,i]).sum()),'negative':int((~y[:,i]&m[:,i]).sum()),'unknown':int((~m[:,i]).sum())} for i in range(len(classes))]})
    leakage=[]
    for a,b in itertools.combinations(patients,2):
        if a.split('_')[0]!=b.split('_')[0]:continue
        if a.rsplit('_',1)[-1]==b.rsplit('_',1)[-1] and not a.endswith('_train'):continue
        count=len(patients[a]&patients[b]);assert count==0;leakage.append({'a':a,'b':b,'intersection':count})
    expert=pd.read_parquet(root/'manifests/mimic_expert_test.parquet');expert=expert[expert.exclusion_reason.eq('')]
    raw=pd.read_csv(Path(build['mimic_root'])/'mimic-cxr-2.1.0-test-set-labeled.csv',dtype={'study_id':str}).rename(columns={'Airspace Opacity':'Lung Opacity'}).set_index('study_id')
    expected=raw.reindex(index=expert.study_id.astype(str),columns=classes)
    assert np.array_equal(expected.eq(1).to_numpy(),np.array([list(v) for v in expert.global_target_vector])=='1')
    assert np.array_equal(expected.isin([0,1]).to_numpy(),np.array([list(v) for v in expert.source_valid_label_mask])=='1')
    provider=ManifestDataProvider(spec,root/'manifests',{'native_2d':Path(build['mimic_root']),'native_3d':ROOT},image_cache_dir=cache,volume_cache_dir=cache,preprocessing_id=protocol['data_binding']['preprocessing_version'])
    provider.assert_formal_ready();quarantine=provider.preflight_quarantine()
    result={'status':'PASS','release':str(root),'protocol_sha256':spec.protocol_sha256,'cohorts':cohorts,'leakage_pairs':leakage,'mask_errors':0,'duplicate_samples':0,'duplicate_ct_reconstructions':0,'expert_csv_exact_match':True,'pixel_checks':pixel_checks,'quarantine_preflight':quarantine,'scope':'Gate A and cache spot checks; final full-architecture GPU lifecycle gate is separate.'}
    output.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(json.dumps({'status':'PASS','cohorts':len(cohorts),'leakage_pairs':len(leakage),'cached_pixel_spot_checks':len(pixel_checks),'expert_csv_exact_match':True}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    if a.output.exists():raise FileExistsError('verification record already exists')
    verify(a.release,a.output)
