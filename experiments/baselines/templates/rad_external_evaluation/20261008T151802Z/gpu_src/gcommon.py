import os,sys,json,hashlib,datetime,pathlib,csv
R=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(R/'src'))
from common import R,BASE,PROJECT,E,X,B,V,read,sha,stat,utc
COORD=PROJECT/'independent_runs/coordination_20260919'
def write(p,obj):
 p=pathlib.Path(p);p=p if p.is_absolute() else R/p
 assert p.resolve().is_relative_to(R)
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n');os.replace(tmp,p)
def digest(obj):return hashlib.sha256(json.dumps(obj,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def csvout(name,rows):
 rows=list(rows)
 write('outputs/external/'+name+'.json',rows)
 if not rows:return
 def flatten(d,prefix=''):
  out={}
  for k,v in d.items():
   if isinstance(v,dict):out.update(flatten(v,prefix+k+'_'))
   else:out[prefix+k]=json.dumps(v) if isinstance(v,list) else v
  return out
 rows=[flatten(r) for r in rows];p=R/'outputs/external'/ (name+'.csv');keys=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def env(device=''):
 e=os.environ.copy();e.update(CUDA_VISIBLE_DEVICES=device,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TMPDIR=str(R/'private/tmp'),MPLCONFIGDIR=str(R/'private/mpl'),CUDA_CACHE_PATH=str(R/'private/cuda_cache'),XDG_CACHE_HOME=str(R/'private/xdg'))
 return e
def torch_setup():
 import ctypes,ctypes.util
 old=ctypes.util.find_library;ctypes.util.find_library=lambda n:'libdl.so.2' if n=='dl' else old(n)
 import torch
 ctypes.util.find_library=old
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 return torch
def load(slot,torch,device):
 sys.path.insert(0,str(R/'private/frozen_model_code'))
 from remcil.training.checkpoint import load_checkpoint
 from remcil.protocol import ProtocolSpec
 assert stat(slot['checkpoint'])==slot['raw_stat'],'checkpoint stat changed'
 l=load_checkpoint(pathlib.Path(slot['checkpoint']),ProtocolSpec.from_dict(read(R/'private/protocol.json')),expected_kind='canonical',expected_stage='T3' if slot['stage']=='Joint' else slot['stage'])
 for k in ['model_state_sha256','architecture_sha256','protocol_sha256']:
  assert getattr(l,k)==slot['model_tensor_sha256' if k=='model_state_sha256' else k]
 assert list(l.seen_class_indices)==slot['seen_class_indices']
 assert stat(slot['checkpoint'])==slot['raw_stat']
 model=l.model.to(device);model.eval();assert all(p.dtype==torch.float32 for p in model.parameters());return model
def forward(model,x,torch,device):
 import numpy as np
 # Same int16 HU -> FP32 + channel semantics as original Volume3DLoader.
 a=torch.from_numpy(np.array(x,copy=True)).to(torch.float32).unsqueeze(1).to(device)
 with torch.inference_mode():
  z=model(a);assert z.dtype==torch.float32 and torch.isfinite(z).all();p=z.sigmoid().cpu().numpy()
 assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all();return p
