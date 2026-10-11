from common import *
import time,traceback
singleton=open(R/'batch.lock','a+');fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB)
write(R/'worker_identity.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19],'utc':utc(),'gpu_uuid':UUID})
jobs=read(R/'configs/c_matrix.json');state={'status':'RUNNING','modules':{'A':'RUNNING','B':'PREPARING','C':'PREPARING','D':'COMPLETE'},'formal_updates':0,'attempts':[]}
def update():
 state['utc']=utc();state['worker_pid']=os.getpid();state['run_progress']={}
 for j in jobs:
  path=R/'runs'/j['name']/'status.json'
  if path.exists():state['run_progress'][j['name']]=read(path)
 write(R/'status.json',state)
def run(argv,label):
 log=R/'logs'/f'{label}.log';state['active_job']=label;state['attempts'].append({'job':label,'start':utc(),'command':argv});update()
 with log.open('a') as f:
  child=subprocess.Popen(argv,stdout=f,stderr=subprocess.STDOUT,cwd=R,env=os.environ)
  state['child_pid']=child.pid
  while child.poll() is None:update();time.sleep(10)
 state['attempts'][-1].update(exit_code=child.returncode,end=utc());update();return child.returncode
try:
 # Family gate is independent. Existing verified checks are reused.
 for fam in ['ewc','si','lwf']:
  f=R/'evidence'/f'{fam}_acceptance.json'
  if not f.exists() or read(f).get('status')!='PASS':run([sys.executable,'-B',str(R/'scripts/c_acceptance.py'),fam],fam+'_acceptance_worker')
 run([sys.executable,'-B',str(R/'scripts/freeze_c.py')],'freeze_c')
 for j in jobs:
  gate=R/'evidence'/f"{j['method']}_acceptance.json"
  if not gate.exists() or read(gate).get('status')!='PASS':event(kind='family_waiting_acceptance',family=j['method']);continue
  verification=R/'runs'/j['name']/'verification.json'
  if verification.exists() and read(verification).get('status')=='COMPLETED':continue
  state['modules']['C']='RUNNING';rc=run([sys.executable,'-B',str(R/'scripts/c_runtime.py'),j['name']],j['name'])
  if rc:state['modules']['C']='ERROR';event(kind='training_engineering_failure',run=j['name'],exit_code=rc)
  else:state['formal_updates']+=18120
 state['modules']['C']='COMPLETE' if all((R/'runs'/j['name']/'verification.json').exists() for j in jobs) else 'INDETERMINATE';state['status']='TRAINING_PHASE_FINISHED';state['active_job']=None;update()
except Exception:
 state['status']='ERROR';state['error']=traceback.format_exc();update();raise
