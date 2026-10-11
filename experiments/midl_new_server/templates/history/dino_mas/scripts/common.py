import os,sys,pathlib,json,hashlib,time,datetime,resource
N=pathlib.Path(__file__).resolve().parents[1]
P=pathlib.Path('${WORK}/history/pretraining')
R=pathlib.Path('${WORK}/history/readout')
S=pathlib.Path('${WORK}/history/source_bce')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='4'
sys.path.insert(0,str(N/'code/src'))
import torch,numpy as np
from remcil.training.runner import RunPlan
from remcil.training.checkpoint import load_checkpoint,model_state_sha256,state_sha256
STAGES=['T0','T1','T2','T3'];SOURCES=['native_2d','native_3d'];SHARED=[0,1,6,10,14]
COUNTS={'T0':[30240,7239],'T1':[9831,4826],'T2':[16578,4826],'T3':[3875,4825]}
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def write(p,x):
 p=pathlib.Path(p);assert p.resolve().is_relative_to(N);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial');q.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));q.replace(p)
def append(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps({'utc':utc(),**x},allow_nan=False)+'\n')
def runtime():
 torch.set_num_threads(4)
 from remcil.training.runtime import configure_runtime
 configure_runtime(plan().config)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
def plan():
 c=read(N/'configs/dmas.json');assert c.pop('method')=={'lambda_mas':1.0}
 return RunPlan.from_dict(c,base_dir=str(N/'configs'))
def mean(x):
 v=[t for t in x if t is not None];return float(np.mean(v)) if v else None
def metrics(details,stage):
 n=[6,10,14,18][STAGES.index(stage)];pd={k:[mean([x[k] for x in details if x['class_id']==c]) for c in range(n)] for k in ['AP','AUROC']}
 return dict(stage=stage,details=details,per_disease=pd,macro={k:mean(v) for k,v in pd.items()},per_source={s:{k:mean([x[k] for x in details if x['source']==s]) for k in ['AP','AUROC']} for s in SOURCES})
def verify_freeze():
 f=read(N/'freeze.json');assert sha(N/'freeze.json')==read(N/'freeze.sha256.json')['sha256']
 expected=dict(f['code_sha256'])
 amendments=N/'implementation_amendments.json'
 if amendments.exists():
  for a in read(amendments):
   assert a['freeze_sha256']==sha(N/'freeze.json')
   for rel,pair in a['changes'].items():
    assert expected[rel]==pair['before'];expected[rel]=pair['after']
 for rel,h in expected.items():assert sha(N/rel)==h,rel
 assert sha(N/'configs/dmas.json')==f['config_sha256'];return f
