#!/usr/bin/env python3
"""Prepare exactly 24 logical sequences and explicit shared-T0/resource dependencies."""
import argparse,copy,json,hashlib,os,shutil
from pathlib import Path
import pandas as pd
from remcil.protocol import ProtocolSpec
from remcil.training.runner import RunPlan,_write_json
from remcil.training.run_lock import process_identity

METHODS=['vanilla','er','lwf','ewc','mas','derpp']
CR=['cr_mean','cr_moment','cr_scale']


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def t0_compatibility(old_plan,new_plan):
    a,b=RunPlan.from_json(old_plan),RunPlan.from_json(new_plan)
    keys=['model_config','optimizer','epochs_per_stage','batch_size','base_data_order_seed','model_init_seed','head_init_seed','warmup_ratio','min_lr_ratio','drop_last']
    ac,bc=a.config.to_dict(),b.config.to_dict()
    for key in keys:
        if ac[key]!=bc[key]:raise ValueError(f'incompatible T0 config {key}')
    if a.spec.source_sampling.to_dict()!=b.spec.source_sampling.to_dict():raise ValueError('T0 sampling differs')
    bindings={}
    for prefix in ['mimic','ctrate']:
        frames=[]
        for plan in [a,b]:
            f=pd.read_parquet(Path(plan.data['manifest_dir'])/f'{prefix}_t0_train.parquet')
            f=f[f.exclusion_reason.eq('')].copy()
            for c in ['global_target_vector','source_valid_label_mask','train_supervision_mask']:f[c]=f[c].str[:6]
            cols=['patient_id','study_id','scan_id','raw_path','processed_path','processed_checksum','global_target_vector','source_valid_label_mask','train_supervision_mask']
            frames.append(f[cols].reset_index(drop=True))
        if not frames[0].equals(frames[1]):raise ValueError('T0 sample/pixel/label/mask/order incompatibility')
        bindings[prefix]={'samples':len(frames[0]),'semantic_sha256':hashlib.sha256(frames[0].to_json(orient='records').encode()).hexdigest()}
    for key in ['image_cache_dir','volume_cache_dir','preprocessing_id','roots']:
        if a.data[key]!=b.data[key]:raise ValueError('T0 preprocessing/cache differs')
    return {'compatibility':'VERIFIED','config_keys':keys,'pixel_label_mask_bindings':bindings,
            'ordered_current_stream_verified':True,
            'selection_reason':'same T0 as all three-stage baselines and four-stage LwF/EWC/MAS; configuration compatibility, not higher test score'}


def prepare(project,out):
    if out.exists():raise FileExistsError('suite exists; do not overwrite')
    out.mkdir(parents=True);(out/'methods').mkdir();(out/'logs').mkdir();(out/'qualification').mkdir()
    (out/'independent_runs').mkdir();(out/'reports').mkdir()
    old3=project/'experiments/formal/release_v0.1.1_seed2027_r3'
    old4=project/'experiments/formal/release_v0.2.0_4stage_seed2027_r1'
    base=json.loads((old4/'plan.json').read_text())
    groups={'three':project/'data/benchmark_v0.1.1','four':project/'data/benchmark_v0.2.0',
            'exposure':project/'data/benchmark_v0.3.0_exposure','delayed':project/'data/benchmark_v0.3.0_delayed'}
    method_configs={}
    for name in METHODS:
        config=json.loads((old4/'methods'/f'{name}.json').read_text());method_configs[name]=config
        _write_json(out/'methods'/f'{name}.json',config)
    for variant in ['mean','moment','scale']:
        config={'schema_version':1,'method':'cr_'+variant,'method_hyperparameters':{'variant':variant,'lambda_reg':1.,'eta':.1,'probes_per_source':64,'q':20,
                'statistics_cap':None,'seed':2027,'probe_microbatch_2d':8,'probe_microbatch_3d':4}}
        _write_json(out/'methods'/f'cr_{variant}.json',config)
    _write_json(out/'methods/shared_t0.json',{'schema_version':1,'method':'shared_t0','method_hyperparameters':{'methods':method_configs}})
    configs={};tasks=[]
    source_run=project/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_lwf'
    for group,release in groups.items():
        folder=out/'protocols'/group;folder.mkdir(parents=True)
        plan=copy.deepcopy(base if group!='three' else json.loads((old3/'plan.json').read_text()))
        plan['protocol']=str(release/'protocol.json');plan['data']['manifest_dir']=str(release/'manifests')
        plan['run'].update(run_id=f'cr_{group}_template',output_dir=str(out/'independent_runs'),device='cuda:0',
                           release_freeze=str(folder/'release_freeze.json'),t0_import=str(folder/'t0_import.json'))
        _write_json(folder/'plan.json',plan);configs[group]=str(folder/'plan.json')
        if group in ('three','four'):
            proof=t0_compatibility(old4/'plan.json',folder/'plan.json')
            proof.update(source_plan=str(old4/'plan.json'),canonical=str(source_run/'checkpoints/canonical_T0.pt'),
                         resume=str(source_run/'checkpoints/complete_T0.pt'),model_state_sha256='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59')
            _write_json(folder/'t0_import.json',proof)
        else:
            aux_id=f'cr_{group}_shared_t0_s2027_20260913_r1';aux_root=out/'independent_runs'/aux_id
            t0plan=copy.deepcopy(plan);t0plan['run'].pop('t0_import');t0plan['run'].update(run_id=aux_id,release_freeze=str(folder/'t0_freeze.json'))
            _write_json(folder/'t0_plan.json',t0plan)
            _write_json(folder/'t0_import.json',{'compatibility':'VERIFIED','source_plan':str(folder/'t0_plan.json'),
                'canonical':str(aux_root/'checkpoints/canonical_T0.pt'),'resume':str(aux_root/'checkpoints/complete_T0.pt'),
                'binding_rule':'exact same protocol/manifest/config; auxiliary uses same supervised stream and online ER/DER++ insertions',
                'method_state_required':METHODS,'model_state_sha256':None})
            tasks.append({'id':'t0_'+group,'kind':'shared_t0','batch':'B','protocol':group,'method':'shared_t0','run_id':aux_id,
                          'run_root':str(aux_root),'plan':str(folder/'t0_plan.json'),'method_config':str(out/'methods/shared_t0.json'),
                          'dependencies':['batch_A_terminal','resource_freeze'],'priority':90})
    # A starts the two Moment runs, then Mean, then Scale. B retains all nine.
    for group in groups:
        methods=['cr_moment','cr_mean','cr_scale'] if group in ('three','four') else ['vanilla','lwf','mas','er','ewc','derpp',*CR]
        for i,name in enumerate(methods):
            run_id=f'cr_{group}_{name}_s2027_20260913_r1'
            tasks.append({'id':group+'_'+name,'kind':'sequence','batch':'A' if group in ('three','four') else 'B',
                'protocol':group,'method':name,'run_id':run_id,'run_root':str(out/'independent_runs'/run_id),
                'plan':configs[group],'method_config':str(out/'methods'/f'{name}.json'),
                'dependencies':['resource_freeze'] if group in ('three','four') else ['batch_A_terminal','resource_freeze','t0_'+group],
                'priority':10+i*2+(group=='four') if group in ('three','four') else 100+i*2+(group=='delayed')})
    for task in tasks:task['dependencies'].insert(0,'protocol:'+task['protocol'])
    for gpu in [0,1]:
        tasks.append({'id':f'resource_gpu{gpu}','kind':'resource','batch':'qualification','protocol':'four','method':'resource',
                      'run_id':f'resource_gpu{gpu}','run_root':str(out/'qualification'/f'gpu{gpu}'),'required_gpu':gpu,
                      'dependencies':['joint_terminal'],'priority':0})
    joint=project/'experiments/formal/joint_references_s2027_20260913_r1'
    dependencies=[]
    for name,pid in [('three_stage',2382280),('four_stage',2382270)]:
        dependencies.append({'name':name,'config':str(joint/name/'config.json'),
            'run_root':str(project/'experiments/formal'/f'formal_joint_{name}_s2027_20260913_r1'),
            'process':process_identity(pid),'pid_at_preparation':pid})
    suite={'suite_id':out.name,'root':str(out),'code_root':str(Path(__file__).resolve().parents[1]),
           'python':str(project/'environment/venv/bin/python'),'gpus':[0,1],'groups':{g:str(p) for g,p in groups.items()},
           'plans':configs,'tasks':tasks,'logical_sequences':24,'joint_dependencies':dependencies,
           'resource_policy':{'q_candidates':[20,50,100],'max_estimated_vanilla_ratio':2.,'same_q_all_variants_protocols':True,
                              'lambda_reg':1.,'statistics_cap':None,'no_test_based_choices':True},
           'old_suites':{'three':str(old3),'four':str(old4)},'joint_suite':str(joint),
           'cpu_validation':str(project/'audits/cr_candidates_20260913/final_cpu.xml'),
           'budget_approval':'explicit user specification CR-Mean/CR-Moment/CR-Scale, seed2027, original per-protocol budgets',
           'checkpoint_selection':'fixed last epoch; no early stopping or test selection',
           'failure_policy':'independent tasks continue; at most one transient OSError retry, same device and epoch-boundary state; mathematical failures block dependencies',
           'report_policy':'automatic after each batch terminal; retain failed/missing/all candidates'}
    assert sum(t['kind']=='sequence' for t in tasks)==24
    _write_json(out/'suite.json',suite)
    _write_json(out/'queue_state.json',{'status':'PREPARED','tasks':{t['id']:{'status':'WAITING_DEPENDENCY','dependencies':t['dependencies']} for t in tasks}})
    pd.DataFrame(tasks).to_csv(out/'run_manifest.csv',index=False)
    for name in ['T0_audit.json','T0_interpretation.json']:
        shutil.copyfile(joint/name,out/name)
    _write_json(out/'candidate_definition.json',{'names':CR,'lambda':1.,'eta':.1,'probe_count_each_source':64,'alpha_interval':[.5,2.],
        'q':'resource gate selects 20, then 50, then 100; no q rescaling of lambda','statistics':'full population K + delta; all legal current-stage unique training objects',
        'ridge':'.01 trace(UUT)/min(d,n-1)+1e-8; identity-centred', 'scale':'max(w0TKw0,.01 positive-energy median,1e-8)',
        'updates':'same original supervised optimizer steps; sparse compensation merged into scheduled steps including final',
        'inference':'one actual shared linear head; previous bias retained for old classes',
        'online_memory':'one teacher, full cell moments, stage probe features/anchors; current probe pixels not historical replay'})
    print(json.dumps({'suite':str(out/'suite.json'),'logical_sequences':24,'auxiliary_t0':2,'resource_jobs':2,'tasks':[t['id'] for t in tasks]}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.project,a.out)
