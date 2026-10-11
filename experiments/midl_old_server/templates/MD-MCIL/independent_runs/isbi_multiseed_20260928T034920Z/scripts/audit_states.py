import sys,json,gc
from pathlib import Path
from runtime import B,R,read,write,sha
sys.path.insert(0,str(R/'code/four-stage/src'))
import torch
from remcil.training.checkpoint import model_state_sha256,state_sha256
torch.set_num_threads(1);rows=[]
for seed in [2028,2029]:
 p=R/f'independent_runs/mas_round3_20260923T201438Z/runs/T0_s{seed}/checkpoints/complete_T0.pt';d=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
 st=torch.load(p.parent/d['method_state_ref']['path'],map_location='cpu',weights_only=False,mmap=True)['method_state']
 assert not any(k in st for k in ['omega','path','collected_states'])
 rows.append({'run_id':f'T0_s{seed}','state_keys':list(st),'SI_path_available':False,'adoption':'rejected: missing true SI path; train one new common T0'})
for m in ['vanilla','er','derpp','lwf','mas']:
 root=R/f'experiments/formal/formal_v011_s2027_20260909_r3_{m}';p=root/'checkpoints/resume_T0.pt';d=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
 h=model_state_sha256(d['model_state_dict']);assert h=='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59'
 row={'run_id':root.name,'model_tensor_sha256':h,'checkpoint':str(p),'checkpoint_sha256':sha(p),'epoch':d['epoch'],'updates':d['global_step'],'historical_gpu':read(root/'environment.json')['CUDA_VISIBLE_DEVICES']}
 assert d['global_step']==9050
 if m in ['er','derpp']:
  st=torch.load(p.parent/d['method_state_ref']['path'],map_location='cpu',weights_only=False,mmap=True)['method_state'];assert state_sha256(st)==d['method_state_ref']['sha256']
  row.update(method_state_source=str(p.parent/d['method_state_ref']['path']),method_state_keys=list(st),memory_keys=list(st['memory']),method_state_semantic_sha256=d['method_state_ref']['sha256'],adoption='eligible online T0 state; on_stage_end is no-op; same model/GPU and T0 trajectory')
 rows.append(row);print(root.name,flush=True);del d;gc.collect()
write(B/'evidence/t0_state_audit.json',rows)
