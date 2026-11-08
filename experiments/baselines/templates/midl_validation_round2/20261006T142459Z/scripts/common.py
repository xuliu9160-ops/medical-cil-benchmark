import os,sys,json,hashlib,datetime,fcntl,subprocess
from pathlib import Path
R=Path(__file__).resolve().parents[1];P=Path('@WORKSPACE@/MD-MCIL');UUID=os.environ.get('CUDA_VISIBLE_DEVICES',''); GPU_INDEX={'@GPU0_UUID@':0,'@GPU1_UUID@':1}.get(UUID)
sys.path.insert(0,str(R/'code/formal/src'))
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);assert p.resolve().is_relative_to(R);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+f'.{os.getpid()}.partial');q.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n');os.replace(q,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def event(**d):
 with (R/'logs/events.jsonl').open('a') as f:f.write(json.dumps({'utc':utc(),**d},default=str)+'\n')
def guard_writes():
 def hook(name,args):
  paths=[]
  if name=='open':
   path,mode,flags=args
   if isinstance(path,(str,bytes,os.PathLike)) and ((flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND)):paths=[path]
  elif name in ['os.mkdir','os.remove','os.rmdir','os.chmod']:paths=[args[0]]
  elif name in ['os.rename','os.replace']:paths=list(args[:2])
  for p in paths:
   path=Path(os.fsdecode(p)).resolve()
   if not path.is_relative_to(R) and str(path)!='/dev/null':raise PermissionError('write outside R denied: '+str(path))
 sys.addaudithook(hook)
def gpu_lease():
 assert GPU_INDEX is not None, 'explicit assigned GPU UUID required'
 if os.environ.get('ROUND2_GPU_LOCK_FD'):
  f=os.fdopen(os.dup(int(os.environ['ROUND2_GPU_LOCK_FD'])),'r+')
 else:
  lock=P/f'independent_runs/coordination_20260919/gpu{GPU_INDEX}.lock'
  lock.parent.mkdir(parents=True,exist_ok=True)
  # O_CREAT without O_TRUNC preserves an existing shared lock inode.
  f=os.fdopen(os.open(lock,os.O_RDWR|os.O_CREAT,0o600),'r+')
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 row=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True).strip()
 assert row.startswith(str(GPU_INDEX)+', '+UUID)
 assert float(row.rsplit(',',1)[1])>=13000, row
 write(R/'evidence'/f'device_lease_gpu{GPU_INDEX}.json',{'utc':utc(),'pid':os.getpid(),'physical_index':GPU_INDEX,'uuid':UUID,'logical_device':'cuda:0','inventory':row,'original_lock_open_mode':'O_RDWR|O_CREAT; existing inode preserved; no truncate/write','minimum_free_MiB':13000})
 return f
