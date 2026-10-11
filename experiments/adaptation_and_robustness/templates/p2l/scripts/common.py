import os,sys,json,hashlib,datetime,csv
from pathlib import Path
W=Path(__file__).resolve().parents[1]
MAINLINE=Path('${WORK}/new_methods')
QUEUE=W.parent
P=Path('${DATA}');V=Path('${WORK}/validation');R=Path('${WORK}/new_methods')
PY='${PYTHON}'
for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='2'
os.environ['CUBLAS_WORKSPACE_CONFIG']=':4096:8';os.environ['PYTHONDONTWRITEBYTECODE']='1'
sys.path.insert(0,str(W/'code'))
SOURCES=['native_2d','native_3d'];METHODS=['AdaptFormer64_seqFT','P2L_CA','L2P','MULTI_LANE','FT_matched','MAS_matched_lambda1']
GPUS=['GPU-b8ae316c-0631-ec12-14d6-56065338d48a','GPU-b47a7e91-db36-553f-d2ad-3bf0986880f3','GPU-51d1adb3-50da-1f50-7b37-b8c73de8e523','GPU-1ed81a4a-7465-26e4-d444-4df23fdaad10']
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':'),ensure_ascii=False).encode()).hexdigest()
def write(p,x):
 p=Path(p);assert p.resolve().is_relative_to(W),p;p.parent.mkdir(parents=True,exist_ok=True)
 q=p.with_name(p.name+f'.{os.getpid()}.partial');q.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False));q.replace(p)
def append(p,x):
 p=Path(p);assert p.resolve().is_relative_to(W);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('a') as f:f.write(json.dumps({'utc':utc(),**x},ensure_ascii=False,allow_nan=False)+'\n')
def csvwrite(p,rows):
 if not rows:return
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);fields=list(dict.fromkeys(k for r in rows for k in r))
 with p.open('w') as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def conf(run):return read((W if run.endswith('_P2L_CA') else MAINLINE)/f'configs/{run}.json')
def root(run):return (W if run.endswith('_P2L_CA') else MAINLINE)/'outputs'/run
def plan(run):
 from remcil.training.runner import RunPlan
 c=conf(run);return RunPlan.from_dict({k:c[k] for k in ('schema_version','protocol','run','data')},base_dir=str(W))
def verify_freeze():
 f=read(W/'freeze.json');assert sha(W/'freeze.json')==(W/'freeze.sha256').read_text().split()[0]
 expected=dict(f['files'])
 for p in sorted((W/'amendments').glob('*.json')):
  a=read(p);assert a['freeze_sha256']==sha(W/'freeze.json')
  for rel,v in a['changes'].items():assert expected.get(rel)==v['before'];expected[rel]=v['after']
 for rel,h in expected.items():assert sha(W/rel)==h,rel
 return f
def blocked_cells():
 d=dict(read(W/'technical_blocks.json')['cells'])
 p=W/'technical_runtime_blocks.json'
 if p.exists():d.update(read(p)['cells'])
 return d
