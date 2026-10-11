"""Apply the explicit user increment once; append jobs through the sole scheduler."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import copy,csv,datetime,shutil,subprocess,sys
from pathlib import Path
from runtime import B,R,read,write,sha
REV=B/'revisions/20260928_increment';REV.mkdir(parents=True,exist_ok=True)
if (REV/'applied.json').exists():raise SystemExit('Already applied; inspect applied.json, do not duplicate')
files=['models.json','all_jobs.json','cil_jobs.json','GPU_ASSIGNMENT.json','REPLACEMENT_MAP.csv','FROZEN_EXECUTION_FILES.json','README.md','HANDOFF.md','completion.json','scripts/runtime.py','scripts/report.py','scripts/preflight_cpu.py','scripts/finalize.py']
for name in files:
 p=REV/'before'/name;p.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(B/name,p)
shutil.copy2(R/'independent_runs/coordination_20260919/state.json',REV/'queue_before.json')
models=read(B/'models.json');jobs=read(B/'all_jobs.json');cil=read(B/'cil_jobs.json');refs=read(B/'references.json')
redundant=next(m for m in models if m['seed']==2027 and m['system']=='S-full' and m['source']=='native_2d')
models.remove(redundant);redundant.update(enters_paper=False,reason='user increment fixes original CXR FT as paper asset irrespective of outcomes; completed earlier rerun retained as redundant')
write(B/'REDUNDANT_RUNS.json',[redundant])
for j in jobs:
 if j['run_id']==redundant['run_id']:j['required_model_sequence']=False;j['enters_paper']=False
new=[]
for fam,method in [('four','ewc'),('shared5','vanilla')]:
 ref=next(r for r in refs if r['family']==fam and r['method']==method and r['system']=='U');rid=f'isbi_{fam}_U_{method}_all_s2027'
 assert not any(j['run_id']==rid for j in jobs)
 model={**ref,'seed':2027,'group':'E','priority':1,'gpu':1,'gpu_uuid':'@GPU1_UUID@','run_id':rid,'run_root':str(B/'runs'/rid),'system_id':f'isbi_{fam}_U_{method}_s2027','status':'PENDING_PREPARATION'}
 oldplan=R/('independent_runs/regularizer_mechanism_20260925T035000Z/configs/ewc_strength_2_plan.json' if fam=='four' else 'independent_runs/shared5_three_stage_s2027_20260919_r1/configs/vanilla_plan.json');p=read(oldplan);original=copy.deepcopy(p)
 p['run'].update(run_id=rid,output_dir=str(B/'runs'),release_freeze=str(B/'configs'/f'{rid}_freeze.json'),device='cuda:0')
 pp=B/'configs'/f'{rid}_plan.json';mp=B/'configs'/f'{rid}_method.json';write(pp,p)
 j={**model,'kind':'cil','plan':str(pp),'method_config':str(mp),'expected_updates':[9050,6040,6040,6040] if fam=='four' else [9050]*3,'dependencies':[],'required_model_sequence':True,'enters_paper':True}
 if fam=='four':
  source=R/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_ewc';cfg=read(source/'resolved_config.json');srcplan={'schema_version':1,'protocol':p['protocol'],'run':cfg['run'],'data':cfg['data']};sp=B/'references/formal_ewc_2027_plan.json';write(sp,srcplan)
  j.update(t0_source=str(source/'checkpoints/complete_T0.pt'),t0_source_plan=str(sp),state_mode='same_method_complete',expected_t0_hash='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59')
  write(mp,{'method':'ewc','study':True,'strength':10000.0,'variant':'original'})
 else:
  desc=read(p['run']['t0_import']);j.update(t0_source=desc['resume'],t0_source_plan=desc['source_plan'],state_mode='native_collected',native_t0_adoption=True,expected_t0_hash='4745005aabf5b9cf99282aeae067941847a211139f11b9d7088fa2224635b9db')
  write(mp,{'schema_version':1,'method':'vanilla','method_hyperparameters':read(Path(ref['reference_path'])/'resolved_config.json')['method']})
 write(B/'configs'/f'{rid}_job.json',j);models.append(model);jobs.append(j);cil.append(j);new.append(j)
 write(REV/f'{rid}_config_diff.json',{'reference':str(oldplan),'original':original,'revised':p,'allowed_changed_fields':['run.run_id','run.output_dir','run.release_freeze','run.device'],'training_randomness_unchanged_2027':True,'T0_source':j['t0_source']})
assert len(models)==80 and len({r['system_id'] for r in models})==74 and len(jobs)==93
write(B/'models.json',models);write(B/'all_jobs.json',jobs);write(B/'cil_jobs.json',cil)
g=read(B/'GPU_ASSIGNMENT.json');g['rule']='2028 GPU0; 2029 GPU1; E U and Shared5 GPU1, E S-full CT GPU0; CXR paper asset is original GPU1 FT; evaluator may use idle GPU with frozen inputs/precision/order and recorded identity'
g['E_Shared5']={**g['E_U'],'reason':'explicit user increment; old FT continuation GPU0 replaced on GPU1'}
g['historical_exceptions']=[{'run_id':'formal_joint_four_stage_s2027_20260913_r1','training_gpu':0,'rule':'reuse historical run; no assertion of hardware invariance'},{'system':'2027 S-full CT versus U','rule':'retain historical cross-GPU comparison and source identities; no expanded factorial experiment'}]
for x in g['new_seeds'].values():x['CUDA_VISIBLE_DEVICES']=str(x['physical_index']);x['logical_device']='cuda:0'
write(B/'GPU_ASSIGNMENT.json',g)
rows=[]
for m in models:
 if m['seed']==2027:rows.append({'old_run_id':m['reference_run_id'],'replacement_run_id':m['run_id'],'system_id':m['system_id'],'fixed_adoption_reason':'user increment: fixed GPU and designated common T0; unconditional adoption independent of scores','status':'PENDING'})
with (B/'REPLACEMENT_MAP.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
write(B/'PAPER_SELECTION.json',{'rule':'fixed by user increment before score comparison','S_full_FT_2027':{'native_2d':'uvs_four_vanilla_native_2d_20260919_r1','native_3d':'isbi_four_Sfull_vanilla_native_3d_s2027'},'redundant_excluded':[redundant['run_id']],'required_systems':74,'required_model_sequences':80,'unchanged_settings':33,'single_seed_rows':99})
write(REV/'applied.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'new_runs':[j['run_id'] for j in new],'redundant_run':redundant['run_id'],'counts':{'systems':74,'models':80,'common_T0':12,'redundant_models':1,'registered_training_jobs_after_append':93},'queue_registration':'PENDING','old_runs_untouched':True})
print('Manifest revision prepared', [j['run_id'] for j in new])
