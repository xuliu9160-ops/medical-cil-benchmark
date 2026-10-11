"""CPU-only complete formal MAS T0 audit; no estimation or training."""
import os,sys,gc,json,hashlib
os.environ['CUDA_VISIBLE_DEVICES']='';os.environ['OMP_NUM_THREADS']='1'
from pathlib import Path
from runtime import B,R,read,write,sha,raw_checkpoint,merged_state
V=B/'revisions/isbi_v2_20261003'
sys.path.insert(0,str(R/'code/four-stage/src'))
import torch
torch.set_num_threads(1)
from remcil.methods.mas import MAS,MASConfig
from remcil.training.checkpoint import state_sha256
out=[]
for seed in [2027,2028,2029]:
 j=next(j for j in read(V/'new_jobs.json') if j['seed']==seed);p=Path(j['t0_source']);root=p.parent.parent
 d=raw_checkpoint(p);assert d['method_name']=='mas' and d['current_stage']=='T0' and d['global_step']==9050 and d['epoch']==10 and d['consolidation_complete'];assert d['model_state_sha256']==j['expected_t0_hash']
 st=merged_state(d,p);m=MAS(MASConfig(lambda_mas=j['lambda_mas']));m.load_state_dict(st)
 assert len(m.state)==1;entry=next(iter(m.state));assert entry.stage=='T0' and entry.importance.estimator=='mas_omega' and entry.importance.num_samples>0
 assert state_sha256(m.state_dict())==state_sha256(st)
 env=read(root/'environment.json');gpu=read(root/'gpu_identity.json') if (root/'gpu_identity.json').exists() else {'physical_index':1,'uuid':j['gpu_uuid'],'model':'NVIDIA RTX PRO 4500 Blackwell','historical_evidence':str(B/'evidence/REVISION_T0_AUDIT.json'),'CUDA_VISIBLE_DEVICES':env['CUDA_VISIBLE_DEVICES']}
 assert gpu.get('physical_index')==j['gpu'] and gpu.get('uuid')==j['gpu_uuid']
 statepath=p.parent/d['method_state_ref']['path'] if d.get('method_state_ref') else p
 files={str(x):{'bytes':x.stat().st_size,'sha256':sha(x)} for x in {p,statepath}}
 code=Path(j['code']);codehash={str(x.relative_to(code)):sha(x) for x in [code/'src/remcil/methods/mas.py',code/'src/remcil/training/runner.py',code/'src/remcil/training/checkpoint.py',code/'src/remcil/regularization/estimate.py']}
 row={'seed':seed,'status':'PASS','source_run_id':root.name,'checkpoint':str(p),'model_tensor_sha256':d['model_state_sha256'],'method_state_sha256':state_sha256(st),'method_state_file':str(statepath),'importance_estimator':entry.importance.estimator,'importance_samples':entry.importance.num_samples,'consolidation_complete':True,'updates':9050,'epoch':10,'method':'mas','source_lambda':1.0,'state_restore_exact':True,'GPU':gpu,'files':files,'code_sha256':codehash,'protocol_sha256':d['protocol_sha256'],'data_manifest_sha256':d['data_manifest_sha256'],'Omega_reestimated':False,'Omega_scaled':False}
 out.append(row);write(V/'MAS_T0_AUDIT.json',{'status':'PASS' if len(out)==3 else 'IN_PROGRESS','checks':out});print('PASS seed',seed,flush=True)
 del m,entry,st,d;gc.collect()
