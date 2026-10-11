"""Freeze, measured-budget and result gates shared by CR queue/reporting."""
import dataclasses,hashlib,json,os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from remcil.training.runner import RunPlan,_write_json
from remcil.training.provenance import git_state,run_identity,check_identity
from remcil.cli.registry import build_method
from remcil.data.synthetic import epoch_batch_sizes,samples_drawn
from remcil.data.exposure import exposure_counts
from remcil.evaluation.artifacts import anonymous_id
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc
from remcil.training.checkpoint import load_checkpoint
from exposure_coverage import verify_epoch_coverage


def read(path):return json.loads(Path(path).read_text())
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def budget(plan):
    result=[]
    for stage in plan.spec.stage_names:
        sizes={}
        for g,prefix in [('native_2d','mimic'),('native_3d','ctrate')]:
            frame=pd.read_parquet(Path(plan.data['manifest_dir'])/f'{prefix}_{stage.lower()}_train.parquet',columns=['exclusion_reason'])
            sizes[g]=int(frame.exclusion_reason.eq('').sum())
        batches={g:epoch_batch_sizes(n,plan.config.batch_size[g],plan.config.drop_last) for g,n in sizes.items()}
        steps=len(batches[plan.spec.source_sampling.anchor_source])
        if plan.spec.source_sampling.exposure_by_stage:
            counts=exposure_counts(plan.spec,stage,sizes,plan.config.batch_size,plan.config.drop_last)
            exposures={g:sum(c[g] for c in counts) for g in sizes}
        else:exposures={g:samples_drawn(bs,steps) for g,bs in batches.items()}
        result.append({'stage':stage,'samples':sizes,'steps_per_epoch':steps,'optimizer_steps':steps*plan.config.epochs_per_stage,
                       'exposures_per_epoch':exposures,'epochs':plan.config.epochs_per_stage})
    return result


def freeze(suite):
    root=Path(suite['root']);destination=root/'resource_freeze.json'
    if destination.exists():return read(destination)
    results=[read(root/'qualification'/f'gpu{g}'/'qualification.json') for g in suite['gpus']]
    if any(r['status']!='PASS' for r in results):raise ValueError('resource/correctness gate did not pass')
    ratios={str(q):max(r['estimated_max_cost_ratio'][str(q)] for r in results) for q in (20,50,100)}
    eligible=[q for q in (20,50,100) if ratios[str(q)]<=2.]
    selected=eligible[0] if eligible else 100
    for name in ['cr_mean','cr_moment','cr_scale']:
        path=root/'methods'/f'{name}.json';config=read(path);config['method_hyperparameters']['q']=selected;_write_json(path,config)
    identity=git_state()
    if identity['dirty']:raise ValueError('cannot freeze dirty execution checkout')
    hypers={p.stem:build_method(p)[0].describe()['hyperparameters'] for p in (root/'methods').glob('*.json')}
    for group,planpath in suite['plans'].items():
        paths=[Path(planpath)]
        aux=Path(planpath).with_name('t0_plan.json')
        if aux.exists():paths.append(aux)
        for p in paths:
            plan=RunPlan.from_json(p)
            _write_json(Path(plan.config.release_freeze),{'git_commit':identity['commit'],'protocol_sha256':plan.spec.protocol_sha256,
                       'common_config_sha256':plan.config.config_sha256,'method_hyperparameters':hypers,
                       'readiness':'GO','budget_approval':suite['budget_approval'],'data_config':plan.data,
                       'execution':{'allowed_cuda_visible_devices':['0','1']},'checkpoint_selection':'fixed last epoch',
                       'candidate_admitted':bool(eligible),'q':selected,'seed':2027,'training_budget':budget(plan)})
    files={}
    for folder in [root/'methods',root/'protocols']:
        for p in folder.rglob('*.json'):files[str(p)]=sha(p)
    for group,release in suite['groups'].items():
        plan=RunPlan.from_json(suite['plans'][group]);p=Path(plan.protocol_path);files[str(p)]=sha(p)
        for name,digest in plan.spec.data_binding.manifest_sha256.items():files[str(Path(plan.data['manifest_dir'])/(name+'.parquet'))]=digest
    record={'status':'GO' if eligible else 'CR_BLOCKED_COST_BASELINES_GO','q':selected,'lambda_reg':1.,'eta':.1,
            'probes_per_source':64,'statistics_cap':None,'candidate_admitted':bool(eligible),'estimated_ratios':ratios,
            'git':identity,'files':files,'alpha_interval':[.5,2.],'cost_policy':'q increases reduce average regularization strength; lambda is not multiplied by q',
            'selection_inputs':'real train-only timings/memory on both GPUs, no dev/test scores'}
    _write_json(destination,record)
    return record


def verify_predictions(root,plan,stage,split):
    frame=pd.read_parquet(root/'predictions'/f'{split}_{stage}.parquet')
    if frame.duplicated(['source','sample_id']).any():raise ValueError('duplicate evaluation sample')
    if not frame.checkpoint_stage.eq(stage).all():raise ValueError('prediction stage mismatch')
    width=plan.spec.cumulative_head_size(stage)
    if not all(list(ids)==list(range(width)) for ids in frame.class_ids):raise ValueError('head mapping mismatch')
    details=read(root/'metrics'/f'{split}_{stage}_per_class.json');lookup={(r['source'],r['class_id']):r for r in details}
    for source,prefix in [('native_2d','mimic'),('native_3d','ctrate')]:
        name=(prefix+'_t0_dev') if split=='dev' else 'mimic_silver_test' if source=='native_2d' else 'ctrate_test'
        expected=pd.read_parquet(Path(plan.data['manifest_dir'])/(name+'.parquet'));expected=expected[expected.exclusion_reason.eq('')].copy()
        key='study_id' if source=='native_2d' else 'scan_id'
        expected['key']=expected[key].map(lambda v:anonymous_id(source,v));expected=expected.sort_values('key')
        part=frame[frame.source.eq(source)].sort_values('sample_id')
        if list(part.sample_id)!=list(expected.key):raise ValueError('test/dev object set changed')
        if list(part.patient_id)!=[anonymous_id(source,v) for v in expected.patient_id]:raise ValueError('patient identity mismatch')
        y=np.stack(part.targets);m=np.stack(part.valid_masks)
        ey=np.array([list(v) for v in expected.global_target_vector])[:,:width]=='1'
        em=np.array([list(v) for v in expected.source_valid_label_mask])[:,:width]=='1'
        if not np.array_equal(y,ey) or not np.array_equal(m,em):raise ValueError('target/mask differs from fixed evaluation manifest')
        scores=torch.tensor(np.stack(part.logits),dtype=torch.float32)
        if not torch.isfinite(scores).all() or not np.allclose(np.stack(part.probabilities),scores.sigmoid().numpy(),atol=1e-7):raise ValueError('invalid scores')
        aps=compute_per_class_ap(scores,torch.tensor(y),torch.tensor(m,dtype=torch.bool))
        aucs=compute_per_class_auroc(scores,torch.tensor(y),torch.tensor(m,dtype=torch.bool))
        for a,u in zip(aps,aucs):
            r=lookup[source,a.class_index]
            for actual,saved in [(a.average_precision if a.defined else None,r['AP']),(u.auroc if u.defined else None,r['AUROC'])]:
                if (actual is None)!=(saved is None) or actual is not None and abs(actual-saved)>1e-12:raise ValueError('metric does not reproduce from predictions')
            if (a.num_positive,a.num_negative)!=(r['positive'],r['negative']):raise ValueError('evaluation support mismatch')
    return details


def verify_run(task):
    import gc
    root=Path(task['run_root']);plan=RunPlan.from_json(task['plan'])
    config=dataclasses.replace(plan.config,run_id=task['run_id'])
    method=build_method(task['method_config'])[0]
    identity=read(root/'provenance.json');check_identity(identity,run_identity(plan.spec,config,method,plan.data))
    stages=plan.spec.stage_names[:1] if task['kind']=='shared_t0' else plan.spec.stage_names
    budgets={r['stage']:r for r in budget(plan)};reports=[]
    for stage in stages:
        cp=load_checkpoint(root/'checkpoints'/f'complete_{stage}.pt',plan.spec,expected_kind='resume',expected_stage=stage)
        check_identity(cp.run_provenance,identity)
        if not cp.consolidation_complete or cp.global_step!=budgets[stage]['optimizer_steps']:raise ValueError('incomplete training/consolidation budget')
        modelhash=cp.model_state_sha256
        if method.name.startswith('cr_'):
            state=cp.method_state;t=plan.spec.stage_index(stage)
            if state['phase']!='complete' or state['step']!=cp.global_step or any(c['coordinate']!=t for c in state['cells'].values()):raise ValueError('CR complete history coordinates mismatch')
            from remcil.compensation.visibility import first_open
            expected={k for k,birth in first_open(plan.spec).items() if birth<=t}
            if set(state['cells'])!=expected:raise ValueError('CR missing/superfluous supervised history cell')
        del cp;gc.collect()
        canon=load_checkpoint(root/'checkpoints'/f'canonical_{stage}.pt',plan.spec,expected_kind='canonical')
        if canon.model_state_sha256!=modelhash:raise ValueError('canonical disagrees with complete checkpoint')
        del canon;gc.collect()
        report=read(root/'reports'/f'stage_{stage}.json');b=budgets[stage]
        coverage=verify_epoch_coverage(run_id=task['run_id'],method=method.name,stage=stage,epochs=config.epochs_per_stage,
                    steps_per_epoch=b['steps_per_epoch'],exposures_per_epoch=b['exposures_per_epoch'],report=report,
                    registry_path=Path(config.output_dir)/'registry.jsonl')
        for split in ['test','dev']:verify_predictions(root,plan,stage,split)
        reports.append({'stage':stage,'model_hash':modelhash,'exposure':coverage,'predictions_recomputed':True})
    result={'status':'PASS','run_id':task['run_id'],'stages':reports}
    _write_json(root/'verification.json',result);return result
