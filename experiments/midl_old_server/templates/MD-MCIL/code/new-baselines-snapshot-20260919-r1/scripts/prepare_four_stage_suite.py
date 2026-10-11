#!/usr/bin/env python3
"""Freeze-ready assets for the authorized two-GPU four-stage matrix."""
import argparse, copy, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from remcil.training.runner import RunPlan
from remcil.visualization.io import atomic_json, digest


def prepare(project, assets, qualification):
    if assets.exists() or qualification.exists():raise FileExistsError('new suite assets already exist')
    release=project/'data/benchmark_v0.2.0';old=project/'experiments/formal/release_v0.1.1_seed2027_r3'
    assets.mkdir(parents=True);qualification.mkdir(parents=True);(qualification/'manifests').mkdir();(assets/'methods').mkdir()
    plan=json.loads((old/'plan.json').read_text());plan['protocol']=str(release/'protocol.json')
    plan['run'].update(run_id='formal_v020_4stage_s2027_template',release_freeze=str(assets/'release_freeze.json'))
    plan['data']['manifest_dir']=str(release/'manifests')
    atomic_json(assets/'plan.json',plan)
    protocol=json.loads((release/'protocol.json').read_text());qp=copy.deepcopy(protocol)
    qp['protocol_id'] += '_qualification';qp['data_binding']['manifest_sha256']={}
    selections={}
    for name in protocol['data_binding']['manifest_sha256']:
        f=pd.read_parquet(release/'manifests'/(name+'.parquet'));f=f[f.exclusion_reason.eq('')].copy()
        if name.endswith('_train'):
            selected=f.iloc[:64 if name.startswith('mimic') else 16].copy()
        else:
            common=name
            for stage in ['t1','t2','t3']:common=common.replace(stage+'_dev','t0_dev')
            if common not in selections:
                y=np.array([list(v) for v in f.global_target_vector]);m=np.array([list(v) for v in f.source_valid_label_mask]);indices=set()
                for c in range(18):
                    for label in ['0','1']:
                        found=np.flatnonzero((m[:,c]=='1')&(y[:,c]==label))
                        if len(found):indices.add(int(found[0]))
                selections[common]=sorted(indices)
            selected=f.iloc[selections[common]].copy()
        p=qualification/'manifests'/(name+'.parquet');selected.to_parquet(p,index=False);qp['data_binding']['manifest_sha256'][name]=digest(p)
    atomic_json(qualification/'protocol.json',qp)
    qualification_plans={}
    for gpu in [0,1]:
        qplan=copy.deepcopy(plan);qplan['protocol']=str(qualification/'protocol.json');qplan['data']['manifest_dir']=str(qualification/'manifests')
        qplan['run'].update(run_id=f'rc_v020_4stage_s2027_gpu{gpu}',run_tier='qualification',release_freeze=None,output_dir=str(qualification/'runs'),epochs_per_stage=2)
        path=qualification/f'plan_gpu{gpu}.json';atomic_json(path,qplan);qualification_plans[str(gpu)]=str(path);RunPlan.from_json(path)
    jobs=[]
    for method in ['vanilla','lwf','mas','er','ewc','derpp']:
        path=assets/'methods'/(method+'.json');path.write_bytes((ROOT/'configs/methods'/(method+'.json')).read_bytes())
        run_id='formal_v020_4stage_s2027_20260912_r1_'+method
        jobs.append({'method':method,'run_id':run_id,'method_config':str(path),'run_root':str(project/'experiments/formal'/run_id)})
    visual={'methods':['vanilla','er','lwf','ewc','mas','derpp'],'stage_columns':['T1','T2','T3'],
        'metrics':['mAP','signed_F','BWT_stage_mean'],'secondary_BWT':'old_class_mean',
        'diseases':['Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion'],
        'final_stage':'T3','delta':'final minus introduction','colors':{'native_2d':'#0072B2','native_3d':'#D55E00'},
        'markers':{'native_2d':'o','native_3d':'s'},'dpi':360,'formats':['png','pdf','svg'],
        'x_range':'include all observed deltas and zero, with symmetric label padding','case_selection':'all fixed silver test samples; no individual case attribution in these two figures',
        'T0_merge':'only if all six actual model hashes and per-class AP/AUROC agree exactly'}
    atomic_json(assets/'visualization_config.json',visual)
    suite={'suite_id':assets.name,'plan':str(assets/'plan.json'),'release':str(release),'jobs':jobs,'gpus':[0,1],
        'python':str(project/'environment/venv/bin/python'),'qualification_plans':qualification_plans,'qualification_root':str(qualification),
        'data_gate':str(project/'audits/four_stage_20260912/gate_a.json'),'protocol_crosscheck':str(project/'audits/four_stage_20260912/protocol_crosscheck.json'),
        'registry':str(project/'experiments/formal/registry.jsonl'),'freeze':str(assets/'release_freeze.json'),
        'tag':'md-mcil-formal-v0.2.0-4stage-s2027-r1','visualization_config':str(assets/'visualization_config.json'),
        'figure_output':str(assets/'figures'),'budget_approval':{'source':'explicit user request 2026-09-12','seed':2027,'epochs_per_stage':10,'source_batches':{'native_2d':32,'native_3d':8},'checkpoint':'last_epoch','same_method_hyperparameters_as':'release_v0.1.1_seed2027_r3'},
        'qualification_methods':['lwf','ewc','mas','derpp'],'resume_policy':'epoch or completed-stage boundary; record each invocation; no automatic config changes'}
    atomic_json(assets/'suite.json',suite);RunPlan.from_json(assets/'plan.json')
    print(json.dumps({'suite':str(assets/'suite.json'),'qualification':str(qualification),'jobs':[j['run_id'] for j in jobs]}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--assets',type=Path,required=True);p.add_argument('--qualification',type=Path,required=True);a=p.parse_args();prepare(a.project,a.assets,a.qualification)
