"""Frozen nine-stage exploration. All writes are confined to this batch."""
import os,sys,json,hashlib,datetime,time,csv
from pathlib import Path
N=Path(__file__).resolve().parents[1]
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(N/'code/src'))
STAGES=[f'T{i}' for i in range(9)]
PARENTS=[0,0,0,1,1,2,2,3,3]
SOURCES=['native_2d','native_3d'];SHARED={0,1,6,10,14};CT_ONLY=[1,2,4,6,8]
COUNTS=[[30240,7239],[9831,4826],[16578,4826],[3875,4825]]
STEPS=[905]*3+[604]*6
NAMES=['Lung Opacity','Cardiomegaly','Lung Nodule','Medical Material','Pericardial Effusion','Bronchiectasis','Atelectasis','Arterial Wall Calcification','Hiatal Hernia','Mosaic Attenuation Pattern','Pleural Effusion','Interlobular Septal Thickening','Coronary Artery Wall Calcification','Lymphadenopathy','Consolidation','Emphysema','Pulmonary Fibrotic Sequela','Peribronchial Thickening']
RUNS=['N9_FT_s2027','N9_MAS025_s2027','N9_MAS1_s2027','N9_MAS4_s2027','N9_SI1000_s2027','N9_LwF1_s2027']
OWNER='N9_shared_T0_s2027'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def write(p,x):
 p=Path(p);assert p.resolve().is_relative_to(N),p;p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+f'.{os.getpid()}.partial');q.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));q.replace(p)
def append(p,x):
 p=Path(p);assert p.resolve().is_relative_to(N);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps({'utc':utc(),**x},ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
 if not rows:return
 p=Path(p);assert p.resolve().is_relative_to(N);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def config(run):return read(N/f'configs/{run}.json')
def plan(run):
 from remcil.training.runner import RunPlan
 c=config(run);c.pop('method');c.pop('_n9');return RunPlan.from_dict(c,base_dir=str(N/'configs'))
def root(run):return N/'outputs'/run
def runtime(p):
 import torch,random,numpy as np
 from remcil.training.runtime import configure_runtime
 torch.set_num_threads(2);configure_runtime(p.config)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
def verify_freeze():
 f=read(N/'freeze.json');assert sha(N/'freeze.json')==(N/'freeze.sha256').read_text().split()[0]
 for rel,h in f['files'].items():assert sha(N/rel)==h,rel
 return f
def seal_check():
 p=N/'outputs/dev_seal.json';d=read(p);assert sha(p)==p.with_suffix('.sha256').read_text().split()[0]
 assert d['freeze_sha256']==sha(N/'freeze.json')
 for rel,h in d['files'].items():assert sha(N/rel)==h,rel
 return d

def require_gpu_authorization():
 p=N/"GPU_PAUSED.json"
 if p.exists():
  raise RuntimeError("N9 GPU jobs PAUSED_BY_USER: explicit renewed user authorization is required; see "+str(p))
