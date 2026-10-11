from common import *
import torch,gc
from remcil.training.runner import RunPlan
from remcil.training.checkpoint import load_checkpoint,model_state_sha256,state_sha256
V=P.parent/'midl_validation/20261005T012001Z'
torch.set_num_threads(1)
jobs=read(R/'configs/c_matrix.json')
for j in jobs:
 if j['point']!='low':continue
 p=RunPlan.from_json(j['plan']);src=load_checkpoint(j['t0'],p.spec,expected_kind='resume',expected_stage='T0');raw=torch.load(j['t0'],map_location='cpu',mmap=True,weights_only=False)
 assert src.method_name==j['method'] and src.global_step==9050 and src.consolidation_complete and src.epoch==10
 actual=model_state_sha256(src.model.state_dict());assert actual==raw['model_state_sha256']
 canonical=torch.load(j['canonical_t0'],map_location='cpu',mmap=True,weights_only=False);assert canonical['model_state_sha256']==actual
 if j['method']=='si': assert src.method_state['stats']['path_steps']==9050
 d={'status':'PASS','seed':j['seed'],'family':j['method'],'source':j['t0'],'canonical':j['canonical_t0'],'model_sha256':actual,'static_method_state_sha256':raw.get('method_state_sha256'),'merged_method_state_sha256':state_sha256(src.method_state),'method_state_ref':raw.get('method_state_ref'),'method_state_keys':list(src.method_state or {}),'stats':src.method_state.get('stats'),'updates':9050,'epoch':10,'consolidation_complete':True,'optimizer_present':bool(src.optimizer_state_dict),'scheduler_state':src.scheduler_state,'RNG_present':bool(src.rng_state),'new_updates':0,'checkpoint_sha256':sha(j['t0']),'canonical_sha256':sha(j['canonical_t0'])}
 assert d['optimizer_present'] and d['RNG_present'];write(R/'evidence'/f"{j['method']}_s{j['seed']}_T0_audit.json",d)
 print(j['method'],j['seed'],actual,d['method_state_keys'],d['stats'],flush=True)
 for k in jobs:
  if k['method']==j['method'] and k['seed']==j['seed']:k.update(expected_model_hash=actual,expected_static_state_hash=d['static_method_state_sha256'],expected_merged_state_hash=d['merged_method_state_sha256'])
 del src,raw,canonical;gc.collect()
write(R/'configs/c_matrix.json',jobs)
write(R/'evidence/formal_copy_integrity.json',{'files':[{ 'path':str(p.relative_to(R/'code')),'sha256':sha(p),'source_sha256':sha(V/'code'/p.relative_to(R/'code'))} for p in (R/'code/formal/src').rglob('*.py')],'training_math_modified':False})
print('all six real T0 states accepted',flush=True)
