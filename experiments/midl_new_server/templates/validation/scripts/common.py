"""MIDL2027 fixed-scope validation; all mutations confined to N."""
import os,sys,pathlib,json,hashlib,datetime,time,csv
N=pathlib.Path(__file__).resolve().parents[1]
P0=pathlib.Path('${DATA}')
P=pathlib.Path('${WORK}/history/pretraining')
M=pathlib.Path('${WORK}/history/dino_mas')
B=pathlib.Path('${WORK}/history/readout')
S=pathlib.Path('${WORK}/history/source_bce')
PY='${PYTHON}'
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8'
sys.path.insert(0,str(N/'code/src'))
STAGES=['T0','T1','T2','T3'];SOURCES=['native_2d','native_3d'];SHARED={0,1,6,10,14}
COUNTS={'T0':[30240,7239],'T1':[9831,4826],'T2':[16578,4826],'T3':[3875,4825]}
ORDERS={'O_PE_EARLY':[[10,1,2,3,4,5],[6,7,8,9],[0,11,12,13],[14,15,16,17]],'O_RANDOM1':[[1,2,11,12,13,14],[3,8,10,17],[0,7,15,16],[4,5,6,9]],'O_RANDOM2':[[1,7,8,10,13,16],[2,3,6,12],[4,9,11,14],[0,5,15,17]],'D':[[0,1,2,3,4,5],[6,7,8,9],[10,11,12,13],[14,15,16,17]]}
NAMES=['Lung Opacity','Cardiomegaly','Lung Nodule','Medical Material','Pericardial Effusion','Bronchiectasis','Atelectasis','Arterial Wall Calcification','Hiatal Hernia','Mosaic Attenuation Pattern','Pleural Effusion','Interlobular Septal Thickening','Coronary Artery Wall Calcification','Lymphadenopathy','Consolidation','Emphysema','Pulmonary Fibrotic Sequela','Peribronchial Thickening']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def write(p,x):
 p=pathlib.Path(p);assert p.resolve().is_relative_to(N),p;p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+f'.{os.getpid()}.partial');q.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));q.replace(p)
def append(p,x):
 p=pathlib.Path(p);assert p.resolve().is_relative_to(N);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps({'utc':utc(),**x},ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
 if not rows:return
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+'.partial')
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with q.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
 q.replace(p)
def plan(run):
 from remcil.training.runner import RunPlan
 c=read(N/f'configs/{run}.json');c.pop('method');return RunPlan.from_dict(c,base_dir=str(N/'configs'))
def matrix():return read(N/'matrix.json')
def config(run):return read(N/f'configs/{run}.json')
def runroot(run):return N/'outputs'/run
def verify_freeze():
 f=read(N/'freeze.json');assert sha(N/'freeze.json')==(N/'freeze.sha256').read_text().split()[0]
 expected=dict(f['files'])
 for a in sorted((N/'evidence/amendments').glob('*.json')):
  x=read(a);assert x['freeze_sha256']==sha(N/'freeze.json')
  for k,v in x['changes'].items():assert expected[k]==v['before'];expected[k]=v['after']
 for rel,h in expected.items():assert sha(N/rel)==h,rel
 return f
def runtime(p):
 import torch
 from remcil.training.runtime import configure_runtime
 torch.set_num_threads(2);configure_runtime(p.config)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
def mean(x):
 x=[v for v in x if v is not None];return sum(x)/len(x) if x else None
def seal_check(group):
 p=N/f'outputs/seals/{group}.json';d=read(p)
 assert sha(p)==p.with_suffix('.sha256').read_text().split()[0]
 assert d['freeze_sha256']==sha(N/'freeze.json')
 for rel,h in d['dev_files'].items():assert sha(N/rel)==h
 return d
