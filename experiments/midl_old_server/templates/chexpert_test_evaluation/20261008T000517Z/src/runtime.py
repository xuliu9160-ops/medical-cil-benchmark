import os,sys,json,hashlib,datetime,ctypes,ctypes.util
from pathlib import Path
R=Path(__file__).resolve().parents[1]
B=Path('@WORKSPACE@/midl_validation/20261005T012001Z')
P=Path('@WORKSPACE@/chexpert_test_preparation/20261006T233406Z')
V2=Path('@WORKSPACE@/midl_validation_round2/20261006T142459Z')
PROJECT=Path('@WORKSPACE@/MD-MCIL')
COORD=PROJECT/'independent_runs/coordination_20260919'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(1<<20),b''):h.update(x)
 return h.hexdigest()
def write(p,d):
 p=Path(p);p=p if p.is_absolute() else R/p
 if not p.resolve().is_relative_to(R):raise PermissionError('write outside E')
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.partial');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n');os.replace(tmp,p)
def stat(p):
 s=Path(p).stat();return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns,'inode':s.st_ino,'device':s.st_dev}
def env(device=''):
 out=os.environ.copy();out.update(CUDA_VISIBLE_DEVICES=device,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TMPDIR=str(R/'tmp'),MPLCONFIGDIR=str(R/'tmp/mpl'),CUDA_CACHE_PATH=str(R/'tmp/cuda'),XDG_CACHE_HOME=str(R/'tmp/cache'))
 return out
def torch_cpu_or_gpu():
 ctypes.CDLL('libdl.so.2');old=ctypes.util.find_library
 ctypes.util.find_library=lambda name:'libdl.so.2' if name=='dl' else old(name)
 try:import torch
 finally:ctypes.util.find_library=old
 torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.use_deterministic_algorithms(True)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 return torch

def load_model(slot,torch,device):
 sys.path.insert(0,str(R/'private/frozen_model_code'))
 from remcil.training.checkpoint import load_checkpoint
 from remcil.protocol import ProtocolSpec
 if stat(slot['checkpoint'])!=slot['checkpoint_stat']:raise ValueError('checkpoint stat drift')
 loaded=load_checkpoint(Path(slot['checkpoint']),ProtocolSpec.from_dict(read(R/'private/inherited/protocol.json')),expected_kind='canonical',expected_stage='T3' if slot['stage']=='Joint' else slot['stage'])
 if loaded.model_state_sha256!=slot['model_tensor_sha256']:raise ValueError('tensor hash drift')
 if stat(slot['checkpoint'])!=slot['checkpoint_stat']:raise ValueError('checkpoint changed during load')
 model=loaded.model.to(device);model.eval()
 if any(p.dtype!=torch.float32 for p in model.parameters()):raise ValueError('non FP32 weights')
 return model,loaded.model_state_sha256
