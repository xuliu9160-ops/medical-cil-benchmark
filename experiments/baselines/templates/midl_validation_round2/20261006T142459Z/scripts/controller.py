from common import *
import time,traceback,signal
PYTHON=str(P/'environment/venv/bin/python')
def alive(d):
 try:return Path(f"/proc/{d['pid']}/stat").read_text().rsplit(')',1)[1].split()[19]==d['start']
 except (OSError,KeyError):return False
def identity(pid):return {'pid':pid,'start':Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]}
def cmdrun(args,log,env,fd):
 with (R/'logs'/log).open('ab',buffering=0) as h:
  c=subprocess.Popen([PYTHON,'-B',str(R/'scripts'/args[0]),*args[1:]],cwd=R,env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(fd,));c.wait();return c.returncode

def train(name):
 j=next(j for j in read(R/'configs/c_matrix.json') if j['name']==name);tag=f"{j['method']}_s{j['seed']}";target=R/'queue'/f'{name}.json';start=time.monotonic();env=dict(os.environ);fd=int(env['ROUND2_GPU_LOCK_FD'])
 try:
  acceptance=R/'evidence'/f'{tag}_acceptance.json'
  if not acceptance.exists():
   write(target,{'status':'TECHNICAL_ACCEPTANCE','utc':utc(),'name':name,'worker':identity(os.getpid())});code=cmdrun(['c_acceptance.py',j['method'],str(j['seed'])],f'{tag}_acceptance.log',env,fd);assert code==0 and read(acceptance)['status']=='PASS',f'acceptance exit {code}'
  write(target,{'status':'TRAINING','utc':utc(),'name':name,'worker':identity(os.getpid())});code=cmdrun(['c_runtime.py',name],f'{name}_train.log',env,fd);assert code==0 and read(R/'runs'/name/'verification.json')['new_formal_updates']==18120,f'training exit {code}'
  write(target,{'status':'COMPLETED_DEV','utc':utc(),'name':name,'wall_seconds':time.monotonic()-start})
 except BaseException as e:write(target,{'status':'FAILED','utc':utc(),'name':name,'error':repr(e),'traceback':traceback.format_exc(),'wall_seconds':time.monotonic()-start})

def status():
 jobs=read(R/'configs/c_matrix.json');out=[];total=0
 for j in jobs:
  state=read(R/'queue'/f"{j['name']}.json") if (R/'queue'/f"{j['name']}.json").exists() else {'status':'PENDING'};saved={}
  for stage in ['T1','T2','T3']:
   f=R/'runs'/j['name']/'reports'/f'stage_{stage}.json'
   if f.exists():saved[stage]=read(f).get('optimizer_steps',0)
  v=R/'runs'/j['name']/'verification.json';n=18120 if v.exists() else sum(saved.values());total+=n;out.append({'name':j['name'],'gpu':j['physical_gpu'],'seed':j['seed'],'strength':j['strength'],'saved_new_updates':n,'saved_stages':saved,**state})
 d={'utc':utc(),'R':str(R),'formal_saved_new_updates':total,'planned_updates':217440,'T0_new_updates':0,'jobs':out,'module_records':{p.stem:read(p) for p in (R/'outputs').glob('*completion.json')},'controller':identity(os.getpid())};write(R/'status.json',d);return d

def main():
 lock=(R/'queue/controller.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);write(R/'queue/identity.json',identity(os.getpid()));jobs=read(R/'configs/c_matrix.json');children={};attempted=set();families=['ewc','si','lwf']
 for j in jobs:
  f=R/'queue'/f"{j['name']}.json"
  if f.exists():
   s=read(f)
   if s['status'] in ['TRAINING','TECHNICAL_ACCEPTANCE']:
    if alive(s.get('worker',{})):raise RuntimeError('existing live worker; refuse duplicate')
    write(f,{**s,'status':'RECOVERABLE_INTERRUPTION','utc':utc()})
 while True:
  for g,(child,h) in list(children.items()):
   if child.poll() is not None:h.close();del children[g]
  for fam in families:
   js=[j for j in jobs if j['method']==fam];gate=R/'outputs'/f'gate_{fam}.json'
   if all((R/'runs'/j['name']/'verification.json').exists() for j in js) and not gate.exists():
    with (R/'logs'/f'gate_{fam}.log').open('ab') as f:subprocess.run([PYTHON,'-B',str(R/'scripts/family_gate.py'),fam],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=f,stderr=subprocess.STDOUT)
  for gpu in [0,1]:
   if gpu in children:continue
   task=None
   # Every eligible family test can proceed independently, without waiting for unrelated family failures.
   for j in [q for q in jobs if q['physical_gpu']==gpu]:
    marker=R/'queue'/f"{j['name']}.json";st=read(marker).get('status') if marker.exists() else 'PENDING'
    if (R/'runs'/j['name']/'verification.json').exists():
     if (R/'outputs'/f"gate_{j['method']}.json").exists() and not (R/'runs'/j['name']/'test_verification.json').exists() and ('test',j['name']) not in attempted:task=('test',j);break
    elif st not in ['FAILED','COMPLETED_DEV'] and ('train',j['name']) not in attempted:task=('train',j);break
   if not task:continue
   old=read(P/'independent_runs/coordination_20260919/state.json');active=[s for s in old['jobs'].values() if s['status'] in ['PENDING','WAITING','RUNNING']]
   if active:continue
   h=(P/f'independent_runs/coordination_20260919/gpu{gpu}.lock').open('r+')
   try:fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:h.close();continue
   kind,j=task;uuid=j['gpu_uuid'];free=float(subprocess.check_output(['nvidia-smi','-i',uuid,'--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).strip())
   if free<13000:h.close();continue
   env={**os.environ,'CUDA_VISIBLE_DEVICES':uuid,'ROUND2_GPU_LOCK_FD':str(h.fileno()),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(R/'tmp'),'MPLCONFIGDIR':str(R/'tmp/mpl')}
   args=[PYTHON,'-B',str(R/'scripts'/('controller.py' if kind=='train' else 'test_job.py')),*(['train',j['name']] if kind=='train' else [j['name']])]
   with (R/'logs'/f"{j['name']}_{kind}_worker.log").open('ab') as log:child=subprocess.Popen(args,cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT,pass_fds=(h.fileno(),),start_new_session=True)
   children[gpu]=(child,h);attempted.add((kind,j['name']));event(kind='launch',task=kind,run=j['name'],gpu=gpu,child=identity(child.pid))
  snapshot=status()
  if not children and len([j for j in jobs if (R/'runs'/j['name']/'test_verification.json').exists()])==12:
   write(R/'outputs/T_completion.json',{'status':'COMPLETE','formal_updates':217440,'sequences':12,'new_T0_updates':0,'utc':utc()});status();break
  if not children and all((R/'runs'/j['name']/'verification.json').exists() or (R/'queue'/f"{j['name']}.json").exists() and read(R/'queue'/f"{j['name']}.json").get('status')=='FAILED' for j in jobs):
   # Exit only after all eligible test attempts were made; retain failures for explicit same-experiment recovery.
   eligible=[j for j in jobs if (R/'outputs'/f"gate_{j['method']}.json").exists() and not (R/'runs'/j['name']/'test_verification.json').exists() and ('test',j['name']) not in attempted]
   if not eligible:write(R/'outputs/T_completion.json',{'status':'PARTIAL_TECHNICAL_BLOCK','utc':utc(),'formal_updates':snapshot['formal_saved_new_updates']});break
  time.sleep(20)
if __name__=='__main__':
 if len(sys.argv)>1 and sys.argv[1]=='train':train(sys.argv[2])
 elif len(sys.argv)>1 and sys.argv[1]=='status':print(json.dumps(status(),indent=2))
 else:main()
