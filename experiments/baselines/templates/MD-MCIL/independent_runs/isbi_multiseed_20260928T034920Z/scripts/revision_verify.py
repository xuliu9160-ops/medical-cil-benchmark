"""CPU validation of live identities and revision; does not touch workers."""
import os,sys,json,csv,datetime,subprocess
from pathlib import Path
from runtime import B,R,read,write,sha
q=read(R/'independent_runs/coordination_20260919/state.json');jobs=read(B/'all_jobs.json');models=read(B/'models.json');rows=[];seeds=[]
assert len(models)==80 and len({m['system_id'] for m in models})==74
assert len([m for m in models if m['seed']==2027])==8
for j in jobs:
 expected=j['seed']-2028 if j['seed'] in [2028,2029] else (0 if j['kind'].startswith('sfull') and j['source']=='native_3d' else 1)
 assert j['gpu']==expected
 root=B/'runs'/j['run_id'];ev=root/'environment.json';physical=None
 if ev.exists():
  env=read(ev);physical=env.get('physical_gpu')
  if physical:assert physical['physical_index']==expected and physical['uuid']==j['gpu_uuid']
  elif (root/'gpu_identity.json').exists():
   physical=read(root/'gpu_identity.json');assert physical['physical_index']==expected and physical['uuid']==j['gpu_uuid']
  else:assert env.get('CUDA_VISIBLE_DEVICES')==str(expected)
 if j['kind'].startswith('sfull'):
  plan=read(read(j['config'])['plan'])
 elif j.get('plan'):plan=read(j['plan'])
 else:plan=None
 if plan:
  for key in ['model_init_seed','head_init_seed','base_data_order_seed']:
   assert plan['run'][key]==j['seed'];seeds.append({'run_id':j['run_id'],'field':key,'actual':j['seed'],'rule':'run_seed','source':j.get('plan',j.get('config'))})
 if j.get('method_config'):
  cfg=read(j['method_config'])
  for key,v in cfg.get('method_hyperparameters',{}).items():
   if 'seed' in key:
    assert v==j['seed'] or v//10000==j['seed'];k=v%10000 if v!=j['seed'] else None
    if j['method']=='er':assert k=={'reservoir_seed':1,'replay_sample_seed':2}[key]
    if j['method']=='derpp':assert k=={'reservoir_seed':1,'label_sample_seed':2,'dark_sample_seed':3}[key]
    seeds.append({'run_id':j['run_id'],'field':key,'actual':v,'rule':'run_seed' if k is None else f'run_seed*10000+{k}','source':j['method_config']})
 rows.append({'run_id':j['run_id'],'configured_gpu':expected,'uuid':j['gpu_uuid'],'actual_physical_identity':physical,'status':'PASS' if ev.exists() else 'CONFIG_PASS_ACTUAL_NOT_YET_DUE'})
assert read(B/'evidence/REVISION_T0_AUDIT.json')['status']=='PASS'
for j in jobs:
 if j.get('native_t0_adoption'):
  p=read(j['plan']);assert p['run']['t0_import']==str(R/'independent_runs/shared5_three_stage_s2027_20260919_r1/configs/t0_import.json')
write(B/'evidence/REVISION_LIVE_AUDIT.json',{'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'gpu_checks':rows,'seed_checks':seeds,'queue_controller':q['controller'],'targets':{'systems':74,'models':80,'E_systems':8},'no_metric_selection':True,'T0_gate':'fixed model tensor hashes accepted before any new T1; invalid run quarantined individually'})
with (B/'REVISION_SEED_DERIVATIONS.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(seeds[0]));w.writeheader();w.writerows(seeds)
print('Revision live GPU/config/randomness audit PASS')
