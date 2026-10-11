#!/usr/bin/env python3
"""Prepare fixed qualification inputs and one formal matrix; launch nothing."""
import argparse, copy, hashlib, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from remcil.protocol import ProtocolSpec
from remcil.training.runner import RunPlan
from remcil.visualization.io import digest, atomic_json
from remcil.evaluation.artifacts import anonymous_id


def prepare(release, assets, qualification, gpu, wait_pid, attempt=1):
    if attempt < 1:raise ValueError("attempt must be positive")
    if assets.exists() or qualification.exists():raise FileExistsError('prepared assets already exist')
    assets.mkdir(parents=True);qualification.mkdir(parents=True);(qualification/'manifests').mkdir()
    base=ROOT.parent.parent
    approved=json.loads((ROOT/'configs/runs/formal_budget_proposal.json').read_text())
    assert approved['status'].startswith('APPROVED')
    protocol=json.loads((release/'protocol.json').read_text());report=json.loads((release/'release_report.json').read_text())
    source_data=base/'source_data';cache=Path(report['cache_root'])
    data={'provider':'manifest','manifest_dir':str(release/'manifests'),
          'roots':{'native_2d':str(source_data/'mimic_cxr_jpg_2.1.0'),'native_3d':str(source_data/'ctrate_media')},
          'image_cache_dir':str(cache),'volume_cache_dir':str(cache),
          'preprocessing_id':protocol['data_binding']['preprocessing_version'],'eval_batch_size':8}
    config=copy.deepcopy(approved['common_training']);config.update(run_id='formal_v011_s2027_template',run_tier='formal',release_freeze=str(assets/'release_freeze.json'))
    plan={'schema_version':1,'protocol':str(release/'protocol.json'),'run':config,'data':data}
    atomic_json(assets/'plan.json',plan);atomic_json(assets/'data_config.json',data)
    # Fixed diagnostic subsets only; no change to formal cohort or hyperparameters.
    qp=copy.deepcopy(protocol);qp['protocol_id']+='__rc_qualification_20260909'
    qdata=copy.deepcopy(data);qdata['manifest_dir']=str(qualification/'manifests')
    selections={}
    for name in protocol['data_binding']['manifest_sha256']:
        frame=pd.read_parquet(release/'manifests'/(name+'.parquet'));frame=frame[frame.exclusion_reason.eq('')].copy()
        source='native_2d' if name.startswith('mimic') else 'native_3d'
        if name.endswith('_train'):
            selected=frame.iloc[:64 if source=='native_2d' else 16].copy()
        else:
            common=name.replace('t1_dev','t0_dev').replace('t2_dev','t0_dev')
            if common not in selections:
                y=np.array([list(v) for v in frame.global_target_vector]);m=np.array([list(v) for v in frame.source_valid_label_mask]);indices=set()
                for c in range(18):
                    for label in ['0','1']:
                        found=np.flatnonzero((m[:,c]=='1')&(y[:,c]==label))
                        if len(found):indices.add(int(found[0]))
                selections[common]=sorted(indices)
            selected=frame.iloc[selections[common]].copy()
        path=qualification/'manifests'/(name+'.parquet');selected.to_parquet(path,index=False);qp['data_binding']['manifest_sha256'][name]=digest(path)
    atomic_json(qualification/'protocol.json',qp)
    qc=copy.deepcopy(config);qc.update(run_id='rc_v011_s2027'+('' if attempt==1 else '_r'+str(attempt)),run_tier='qualification',release_freeze=None,output_dir=str(qualification/'runs'),epochs_per_stage=2)
    qplan={'schema_version':1,'protocol':str(qualification/'protocol.json'),'run':qc,'data':qdata};atomic_json(qualification/'plan.json',qplan)
    # Preserve selection; pin four existing full model inputs, verifying the new cache binding.
    old_path=base/'independent_runs/baseline_suite_20260909T155129Z/visualization/case_manifest.json'
    cases=json.loads(old_path.read_text());cases['parent_case_manifest_sha256']=digest(old_path)
    cases['protocol_version']=qp['protocol_version'];cases['release_adoption']='Same pre-comparison hash-selected dev cases; model input pixels identical; paths pinned for formal reuse.'
    (assets/'case_inputs').mkdir();lookup={}
    for line in (release/'adopted_cache.jsonl').open():
        row=json.loads(line);lookup[row['sample_id']]=row
    case_identity={}
    for source,name,key in [('native_2d','mimic_t0_dev','study_id'),('native_3d','ctrate_t0_dev','scan_id')]:
        frame=pd.read_parquet(release/'manifests'/(name+'.parquet'))
        for row in frame.loc[frame.exclusion_reason.eq('')].itertuples():
            old_id=hashlib.sha256(('MD-MCIL-pilot-v1:'+source+':'+str(getattr(row,key))).encode()).hexdigest()
            case_identity[old_id]=(anonymous_id(source,getattr(row,key)),anonymous_id(source,row.patient_id))
    for case in cases['cases']:
        original=np.load(case['model_input_path'],allow_pickle=False)
        row=lookup[case['sample_id']];cached=np.load(row['path'],allow_pickle=False)
        if case['modality']=='native_2d':actual=((torch.as_tensor(cached).float()/255.-.5)/.25).numpy()
        else:actual=cached.astype(np.float32)
        actual=actual[None]
        if not np.array_equal(actual,original):raise ValueError('formal case preprocessing differs from the frozen case')
        path=assets/'case_inputs'/(case['case_id']+'.npy');np.save(path,original,allow_pickle=False)
        assert digest(path)==case['model_input_sha256']
        case['model_input_path']=str(path);case['protocol_semantic_sha256']=ProtocolSpec.from_dict(protocol).protocol_sha256
        case['bound_processed_checksum']=row['checksum']
        case['selection_sample_id']=case['sample_id'];case['selection_patient_id']=case['patient_id']
        case['sample_id'],case['patient_id']=case_identity[case['sample_id']]
    atomic_json(assets/'case_manifest.json',cases)
    suite_id='formal_v011_s2027_20260909'+('' if attempt==1 else '_r'+str(attempt));methods=['vanilla','er','lwf','ewc','mas','derpp'];jobs=[]
    for method in methods:
        run_id=suite_id+'_'+method;root=Path(config['output_dir'])/run_id
        if root.exists():raise FileExistsError('formal run ID already exists')
        mapping={stage:str(root/'checkpoints'/('canonical_'+stage+'.pt')) for stage in ProtocolSpec.from_dict(protocol).stage_names}
        atomic_json(assets/(method+'_checkpoints.json'),mapping)
        jobs.append({'method':method,'run_id':run_id,'method_config':str(ROOT/'configs/methods'/(method+'.json')),'run_root':str(root),'mapping':str(assets/(method+'_checkpoints.json'))})
    visual=json.loads((old_path.parent/'attribution_config.json').read_text());visual.update(integration_steps=64,quadrature='power_gauss_legendre',
        case_manifest_sha256=digest(assets/'case_manifest.json'),calibration_file=str(assets/'attribution_scale.json'),
        shared_t0_checkpoint=str(Path(jobs[0]['run_root'])/'checkpoints/canonical_T0.pt'),run_tier='formal')
    atomic_json(assets/'attribution_config.json',visual)
    suite={'suite_id':suite_id,'plan':str(assets/'plan.json'),'qualification_plan':str(qualification/'plan.json'),
           'qualification_result':str(qualification/'qualification_result.json'),'release':str(release),
           'data_gate':str(base/'audits/takeover_20260909/release_v0.1.1_gate_a.json'),
           'freeze':str(assets/'release_freeze.json'),'tag':'md-mcil-formal-v0.1.1-s2027-r'+str(attempt),'gpu':gpu,'wait_pids':[wait_pid],
           'python':str(base/'environment/venv/bin/python'),'jobs':jobs,'case_manifest':str(assets/'case_manifest.json'),
           'visualization_config':str(assets/'attribution_config.json'),'data_config':str(assets/'data_config.json'),
           'registry':str(Path(config['output_dir'])/'registry.jsonl'),'visualization_root':str(Path(config['output_dir'])/'visualization'),
           'budget_approval':approved['approval']}
    atomic_json(assets/'suite.json',suite)
    RunPlan.from_json(assets/'plan.json');RunPlan.from_json(qualification/'plan.json')
    print(json.dumps({'assets':str(assets),'qualification':str(qualification),'case_pixels_identical':True,'gpu':gpu,'run_ids':[j['run_id'] for j in jobs]}))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--release',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--qualification',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);p.add_argument('--wait-pid',type=int,required=True);p.add_argument('--attempt',type=int,default=1);a=p.parse_args();prepare(a.release,a.assets,a.qualification,a.gpu,a.wait_pid,a.attempt)
