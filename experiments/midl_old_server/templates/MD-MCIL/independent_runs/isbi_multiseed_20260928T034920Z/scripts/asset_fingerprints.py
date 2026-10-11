"""Index large immutable assets without placing them inside the evidence ZIP."""
import os,csv,gc
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from runtime import B,read,sha
import torch
torch.set_num_threads(1)
p=B/'SERVER_ASSET_INDEX.csv';rows=list(csv.DictReader(p.open()));count=0
for r in rows:
 f=Path(r['server_path']);r['fingerprint_source']=''
 if r.get('sha256'):continue
 if f.suffix=='.parquet':r['sha256']=sha(f);r['fingerprint_status']='direct file SHA-256';r['fingerprint_source']=str(f)
 elif f.suffix=='.pt':
  d=torch.load(f,map_location='cpu',weights_only=False,mmap=True)
  if isinstance(d,dict) and d.get('model_state_sha256'):
   r['model_tensor_sha256']=d['model_state_sha256'];r['fingerprint_status']='checkpoint-declared normalized model SHA-256; file bytes not rehashed';r['fingerprint_source']=str(f)+'#model_state_sha256'
  elif isinstance(d,dict) and d.get('method_state_sha256'):
   r['method_state_semantic_sha256']=d['method_state_sha256'];r['fingerprint_status']='checkpoint-declared method-state SHA-256; file bytes not rehashed';r['fingerprint_source']=str(f)+'#method_state_sha256'
  elif f.name.startswith('deploy_') or ('model' in d and 'cursor' in d):
   stage=f.stem.split('_')[-1] if f.name.startswith('deploy_') else d['stage'];resource=f.parent.parent/'resources'/f'{stage}.json'
   if resource.exists():r['model_tensor_sha256']=read(resource)['model_sha256'];r['fingerprint_status']='original source-model stage resource tensor SHA-256';r['fingerprint_source']=str(resource)
   else:r['sha256']=sha(f);r['fingerprint_status']='direct file SHA-256'
  else:r['sha256']=sha(f);r['fingerprint_status']='direct file SHA-256'
  del d;gc.collect()
 count+=1
fields=list(dict.fromkeys(k for r in rows for k in r))
with p.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
print('indexed existing asset fingerprints:',count)
