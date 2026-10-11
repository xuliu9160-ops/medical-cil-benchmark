"""Fast preparation checks without CUDA or training; no performance thresholds."""
import json,sys,hashlib,subprocess,ast
from pathlib import Path
from runtime import B,R,read,write,sha
jobs=read(B/'all_jobs.json');models=read(B/'models.json');refs=read(B/'references.json');checks=[]
assert len(models)==80 and len({m['system_id'] for m in models})==74
assert len(jobs)==93 and len({j['run_id'] for j in jobs})==93
assert len([j for j in jobs if j['kind'] in ['t0','sfull_t0']])==12
for f in (B/'scripts').glob('*.py'):ast.parse(f.read_text())
for j in jobs:
 if j['seed'] in [2028,2029]:assert j['gpu']==j['seed']-2028
 if j['seed']==2027:assert j['gpu']==(0 if j['kind'].startswith('sfull') and j['source']=='native_3d' else 1)
 assert Path(j['code']).exists()
 if j['kind'] in ['t0','cil']:
  p=read(j['plan']);assert p['run']['model_init_seed']==j['seed'] and p['run']['base_data_order_seed']==j['seed'] and p['run']['head_init_seed']==j['seed'] and p['run']['model_config']['head_init_seed']==j['seed']
  assert read(p['run']['release_freeze'])['readiness']=='GO'
  if j.get('method_config'):
   m=read(j['method_config']);h=m.get('method_hyperparameters',{})
   if 'capacity' in h:assert h['capacity']==500 and h['replay_batch_size']==4
   if j['method']=='mir':assert h['candidates']==50
   for key,value in h.items():
    if 'seed' in key:assert value==j['seed'] or value//10000==j['seed']
  if j['family']=='four':assert j['expected_updates']==([9050] if j['kind']=='t0' else [9050,6040,6040,6040])
  if j.get('t0_source'):
   sp=read(j['t0_source_plan'])
   for k in ['model_config','optimizer','epochs_per_stage','batch_size','base_data_order_seed','model_init_seed','head_init_seed','warmup_ratio','min_lr_ratio','drop_last']:assert p['run'][k]==sp['run'][k]
 checks.append({'run_id':j['run_id'],'status':'PASS','gpu':j['gpu'],'seed':j['seed'],'kind':j['kind']})
for ref in refs:
 if ref['code_commit']:
  head=subprocess.check_output(['git','-C',ref['code'],'rev-parse','HEAD'],text=True).strip();assert head==ref['code_commit'],(ref['reference_run_id'],head,ref['code_commit'])
assert read(B/'evidence/T0_CROSS_PROTOCOL_SEMANTICS.json')['status']=='PASS'
audit=read(B/'evidence/t0_direct_audit.json');group=[r for r in audit if r['family']=='four' and r['system']=='U' and r['method'] in ['ewc','si','mas','lwf','mir']];assert len(group)==5 and len({r['model_tensor_sha256'] for r in group})==1
for family in ['exposure','delayed','shared5']:
 a=[r for r in audit if r['family']==family];assert len({r['model_tensor_sha256'] for r in a})==1
write(B/'evidence/CPU_PREFLIGHT.json',{'status':'PASS','checks':checks,'model_sequences':80,'systems':74,'common_T0_dependencies':12,'scope':'identity, config/seed rules, original code commits, budget definitions, T0 evidence; runtime completion not yet due'})
print('CPU preflight PASS: 93 jobs including one redundant, 80 required sequences, 74 systems')
