
# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import sys,json,copy,subprocess,pathlib,shlex,hashlib,csv
from runtime import B,R,read,write,sha
refs=read(B/'references.json');models=read(B/'models.json');jobs=[];seeds=[];diffs=[]
UUID={0:'@GPU0_UUID@',1:'@GPU1_UUID@'}
def ref(f,m):return next(x for x in refs if x['family']==f and x['method']==m and x['system']=='U')
def original_plan(x):
 cfg=read(pathlib.Path(x['reference_path'])/'resolved_config.json')
 if x['family']=='shared5':proto=read(R/'independent_runs/shared5_three_stage_s2027_20260919_r1/configs/mas_plan.json')['protocol']
 else:proto=str(pathlib.Path(cfg['data']['manifest_dir']).parent/'protocol.json')
 assert pathlib.Path(proto).exists(),proto
 return {'schema_version':1,'protocol':proto,'run':copy.deepcopy(cfg['run']),'data':cfg['data']}
def method(x,seed):
 h=copy.deepcopy(read(pathlib.Path(x['reference_path'])/'resolved_config.json')['method']);m=x['method']
 if m in ['si','ewc'] and x['family']=='four':return {'method':m,'study':True,'strength':h.get('strength',h.get('lambda_ewc')),'variant':'original'}
 for k,v in list(h.items()):
  if 'seed' in k:
   assert v==2027 or v//10000==2027,(k,v)
   h[k]=seed if v==2027 else seed*10000+v%10000
   seeds.append({'run_reference':x['reference_run_id'],'seed':seed,'field':'method.'+k,'old_value':v,'actual_value':h[k],'rule':'seed' if v==2027 else 'seed*10000+original_offset','source':str(pathlib.Path(x['reference_path'])/'resolved_config.json')})
 return {'schema_version':1,'method':m,'method_hyperparameters':h}
def plan(x,seed,rid):
 p=original_plan(x);old=copy.deepcopy(p)
 for k in ['model_init_seed','head_init_seed','base_data_order_seed']:p['run'][k]=seed
 p['run']['model_config']['head_init_seed']=seed
 for k in ['model_init_seed','head_init_seed','base_data_order_seed','model_config.head_init_seed']:seeds.append({'run_reference':x['reference_run_id'],'seed':seed,'field':'run.'+k,'old_value':2027,'actual_value':seed,'rule':'training seed, no data split changes','source':str(pathlib.Path(x['reference_path'])/'resolved_config.json')})
 p['run'].update(run_id=rid,output_dir=str(B/'runs'),release_freeze=str(B/'configs'/f'{rid}_freeze.json'),device='cuda:0')
 p['run'].pop('t0_import',None)
 write(B/'configs'/f'{rid}_plan.json',p)
 diffs.append({'run_id':rid,'reference':x['reference_path'],'original':old,'new':p,'data_fields_unchanged':old['data']==p['data'],'protocol_unchanged':old['protocol']==p['protocol']})
 return str(B/'configs'/f'{rid}_plan.json')
def budgets(x):
 root=pathlib.Path(x['reference_path']);reports=sorted((root/'reports').glob('stage_T*.json'))
 return [read(p)['optimizer_steps'] for p in reports]
for fam in ['four','exposure','delayed','shared5']:
 for s in [2028,2029]:
  x=ref(fam,'vanilla');rid=f'isbi_T0_{fam}_s{s}';p=plan(x,s,rid)
  capture={m:method(ref(fam,m),s) for m in (['er','derpp'] if fam in ['four','exposure','delayed'] else [])}
  if fam=='four':
   # SI implementation is byte-identical to the strength study SI module.
   capture['si']={'schema_version':1,'method':'si','method_hyperparameters':{'strength':1000.0,'damping':.1}}
   capture['mir']=method(ref(fam,'mir'),s)
  jobs.append(dict(kind='t0',run_id=rid,code=str(R/'code/new-baselines-snapshot-20260919-r1') if fam=='four' else x['code'],plan=p,reference_run_id=x['reference_run_id'],reference_path=x['reference_path'],gpu=s-2028,gpu_uuid=UUID[s-2028],seed=s,priority=1 if fam=='four' else 2 if fam=='shared5' else 3,family=fam,capture_methods=capture,expected_updates=budgets(x)[:1],dependencies=[]))
for row in models:
 if row['system']!='U' or row['method']=='joint':continue
 x=ref(row['family'],row['method']);s=row['seed'];rid=row['run_id'];p=plan(x,s,rid)
 mc=B/'configs'/f'{rid}_method.json';write(mc,method(x,s))
 j={**row,'kind':'cil','plan':p,'method_config':str(mc),'gpu_uuid':UUID[row['gpu']],'expected_updates':budgets(x),'dependencies':[]}
 if row['method'] not in ['rebll','rldam']:
  if s==2027:
   sr=pathlib.Path(ref('four','mas')['reference_path']);j['t0_source']=str(sr/'checkpoints/complete_T0.pt')
   srcp=B/'references/mas_2027_plan.json';write(srcp,original_plan(ref('four','mas')));j['t0_source_plan']=str(srcp)
   j['expected_t0_hash']='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59'
   if row['method'] in ['er','derpp']:
    j['t0_state_source']=str(pathlib.Path(ref('three',row['method'])['reference_path'])/'checkpoints/resume_T0.pt');j['state_mode']='historical_online'
   else:j['state_mode']='boundary'
  else:
   f='four' if row['family']=='three' else row['family'];dep=f'isbi_T0_{f}_s{s}';producer=next(z for z in jobs if z['run_id']==dep)
   j.update(t0_source=str(B/'runs'/dep/'checkpoints/complete_T0.pt'),t0_source_plan=producer['plan'],state_mode='collected' if row['method'] in producer['capture_methods'] else 'boundary',dependencies=[dep])
 jobs.append(j)
write(B/'cil_jobs.json',jobs);write(B/'CONFIG_DIFFS.json',diffs)
with (B/'SEED_DERIVATIONS.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=seeds[0].keys());w.writeheader();w.writerows(seeds)
for j in jobs:
 path=B/'configs'/f'{j["run_id"]}_job.json';write(path,j)
 subprocess.run([str(R/'environment/venv/bin/python'),str(B/'scripts/runtime.py'),str(path),'--prepare'],cwd=j['code'],check=True)
print('CIL/T0 configurations frozen:',len(jobs))
