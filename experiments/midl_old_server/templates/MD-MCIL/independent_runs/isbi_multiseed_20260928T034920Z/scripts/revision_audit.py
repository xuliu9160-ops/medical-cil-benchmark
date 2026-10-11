"""CPU-only direct tensor/state audit for the user increment; no metrics selection."""
import os,sys,gc,datetime
os.environ['CUDA_VISIBLE_DEVICES']=''
from runtime import B,R,read,write,sha,merged_state
sys.path.insert(0,str(R/'code/four-stage/src'))
import torch
from remcil.training.checkpoint import model_state_sha256,state_sha256
torch.set_num_threads(1)
H='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59'
S='4745005aabf5b9cf99282aeae067941847a211139f11b9d7088fa2224635b9db'
checks=[(B/'runs/isbi_T0_four_s2028', '724be1c0baecfe6a0c3591f24046ab629612c649a967f858578600cc4cabd81e'),(B/'runs/isbi_T0_four_s2029','6346f2563960a8216863c262cc22dfa95144f45a28839cdfd72c2facbc6dbb00'),(R/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_ewc',H),(R/'independent_runs/shared5_three_stage_s2027_20260919_r1/runs/shared5_shared_t0_s2027_r1',S)]
for source,h in [('native_2d','cc4ab28b61b925d0df9f013805537eab2b0524da486f3db5dd08f79e68ca00b3'),('native_3d','950d9a44df74633666bb1c358823c1f77777bfcbb3c3c52677ebcc1617c3ab0e')]:
 for m in (['vanilla','mas'] if source=='native_2d' else ['mas']):checks.append((R/f'independent_runs/unified_vs_separate_20260919/runs/uvs_four_{m}_{source}_20260919_r1',h))
rows=[]
for root,expected in checks:
 p=root/'checkpoints/complete_T0.pt';d=torch.load(p,map_location='cpu',weights_only=False,mmap=True);h=model_state_sha256(d.get('model_state_dict',d.get('model')))
 row={'run_id':root.name,'checkpoint':str(p),'model_tensor_sha256':h,'expected_model_tensor_sha256':expected,'status':'PASS' if h==expected else 'MISMATCH','updates':d.get('global_step',d.get('cursor')),'bytes':p.stat().st_size,'checkpoint_sha256':sha(p)}
 if 'model_state_dict' in d:
  st=merged_state(d,p);row['method_state_keys']=list(st or {});row['method_state_semantic_sha256']=state_sha256(st)
  if root.name.startswith('isbi_T0_four'):
   row['capture_keys']=list(st['collected_states']);row['capture_updates']=st['steps'];row['capture_complete']=st['complete'];assert st['steps']==9050 and st['complete'];assert set(st['collected_states'])=={'si','er','derpp','mir'}
   row['si_stats']=st['collected_states']['si'].get('stats');assert st['collected_states']['si']['stats']['path_steps']==9050
  if root.name=='shared5_shared_t0_s2027_r1':assert 'vanilla' in st['collected_states'];row['vanilla_state_semantic_sha256']=state_sha256(st['collected_states']['vanilla'])
 env=read(root/'environment.json');row['environment']=env.get('physical_gpu',{'CUDA_VISIBLE_DEVICES':env.get('CUDA_VISIBLE_DEVICES'),'gpu':env.get('gpu')});rows.append(row);print(root.name,row['status'],h,flush=True)
 del d;gc.collect()
prior=read(B/'evidence/t0_direct_audit.json');fixed=[r for r in prior if r['family']=='four' and r['system']=='U' and r['method'] in ['ewc','si','mas','lwf','mir']];assert len(fixed)==5 and all(r['model_tensor_sha256']==H for r in fixed)
write(B/'evidence/REVISION_T0_AUDIT.json',{'generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'MISMATCH','checks':rows,'previous_direct_checks_preserved':fixed,'round3_matching':'new four T0 equals supplied round3 targets, with genuine SI path and isolated ER/DER/MIR online state; completed producer retained'})
