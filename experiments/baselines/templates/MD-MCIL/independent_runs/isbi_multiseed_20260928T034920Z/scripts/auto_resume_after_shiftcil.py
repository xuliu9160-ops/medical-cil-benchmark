"""CPU-only one-shot dependency latch; never launches or stops GPU jobs."""
import argparse,datetime,fcntl,hashlib,json,os,time,traceback
from pathlib import Path
B=Path(__file__).resolve().parents[1];Q=B.parent/'coordination_20260919'
def read(p):return json.loads(Path(p).read_text())
def write(p,obj):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+f'.{os.getpid()}.partial')
 with tmp.open('w') as f:json.dump(obj,f,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def identity(pid):
 try:return {'pid':pid,'start':Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]}
 except OSError:return None
def active_shift_processes(root):
 result=[]
 for p in Path('/proc').iterdir():
  if not p.name.isdigit():continue
  try:
   args=(p/'cmdline').read_bytes().split(b'\0');args=[a.decode(errors='replace') for a in args if a]
   if not args or 'python' not in Path(args[0]).name.lower():continue
   cwd=(p/'cwd').resolve()
   if str(root) in args[0] or (cwd==root and any('round1' in a for a in args[1:])):
    result.append({'pid':int(p.name),'command':args})
  except (OSError,PermissionError):continue
 return result
def terminal_evidence(config,plan_bytes,status,done,timings):
 ids=config['expected_job_ids'];reasons=[]
 if hashlib.sha256(plan_bytes).hexdigest()!=config['plan_sha256']:reasons.append('shiftCIL frozen plan changed; explicit review needed')
 if status.get('state')!='complete':reasons.append('shiftCIL queue and final report not complete')
 if status.get('active'):reasons.append('shiftCIL active workers remain')
 if status.get('formal_completed')!=len(ids):reasons.append('shiftCIL formal completion count not complete')
 missing=[i for i in ids if i not in done or i not in timings or timings.get(i,{}).get('state')!='complete' or timings.get(i,{}).get('run')!=done.get(i)]
 if missing:reasons.append(f'{len(missing)} planned runs lack matching completion records')
 return reasons

def inspect(config):
 root=Path(config['shiftcil_root']);folder=Path(config['shiftcil_queue']);status=read(folder/'status.json');done=read(folder/'completed.json');timings=read(folder/'completed_timings.json')
 reasons=terminal_evidence(config,Path(config['plan']).read_bytes(),status,done,timings)
 if not reasons:
  for job in config['expected_job_ids']:
   run=Path(done[job]);record=read(run/'status.json');archive=read(run/'checkpoint_archive.json')
   if record.get('state')!='evaluated' or not archive.get('sha256_verified') or not (run/'round1_metrics.json').exists():reasons.append('run evidence incomplete: '+job)
 processes=active_shift_processes(root)
 if processes:reasons.append('shiftCIL processes have not exited')
 return {'checked_utc':now(),'ready':not reasons,'reasons':reasons,'shiftcil_state':status.get('state'),'completed':sum(i in done for i in config['expected_job_ids']),'expected':len(config['expected_job_ids']),'active':status.get('active',[]),'pending':status.get('pending'),'processes':processes}

def enabled(config):
 control=read(B/'EXECUTION_CONTROL.json');pauses=read(Q/'BATCH_PAUSES.json');p=pauses.get(config['batch'],{})
 return control.get('auto_resume_enabled') is True and control.get('auto_resume_gate_id')==config['gate_id'] and p.get('paused') is True and p.get('auto_resume_gate_id')==config['gate_id']

def release(config,proof):
 with (Q/'registry.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  if not enabled(config):return False
  # Recheck under the same registry lock immediately before changing our batch switch.
  proof=inspect(config)
  if not proof['ready']:return False
  pauses=read(Q/'BATCH_PAUSES.json');row=pauses[config['batch']];row.update(paused=False,resumed_utc=now(),reason='Explicit user conditional resume: all pinned shiftCIL runs and final report complete; shiftCIL processes exited',dependency_evidence=str(B/'auto_resume_shiftcil/release_evidence.json'))
  write(B/'auto_resume_shiftcil/release_evidence.json',{'status':'DEPENDENCY_SATISFIED','gate_id':config['gate_id'],'proof':proof,'operation':'release only ISBI batch pause; original sole GPU scheduler dispatches remaining jobs'})
  write(Q/'BATCH_PAUSES.json',pauses)
  control=read(B/'EXECUTION_CONTROL.json');control.update(desired_state='RUNNING',observed_state='RESUME_RELEASED',auto_resume_enabled=False,resumed_utc=now(),resume_reason=row['reason']);write(B/'EXECUTION_CONTROL.json',control)
  completion=read(B/'completion.json');completion['execution_control']={'desired_state':'RUNNING','observed_state':'RESUME_RELEASED','resumed_utc':control['resumed_utc'],'dependency_evidence':row['dependency_evidence']};completion['previous_ETA_valid']=False;write(B/'completion.json',completion)
 return True

def main(once=False):
 config=read(B/'auto_resume_shiftcil/config.json');folder=B/'auto_resume_shiftcil'
 with (folder/'watcher.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  if not once:write(folder/'process.json',{'identity':identity(os.getpid()),'started_utc':now(),'purpose':'CPU-only one-shot dependency release; not a GPU scheduler','config':str(folder/'config.json')})
  while True:
   try:
    proof=inspect(config)
    state='READY_DRY_RUN' if proof['ready'] else 'WAITING_FOR_SHIFT_CIL'
    if not once:
     if not enabled(config):write(folder/'status.json',{'state':'CANCELLED_OR_ALREADY_RELEASED','utc':now()});return
     if proof['ready'] and release(config,proof):write(folder/'status.json',{'state':'RELEASED_TO_ORIGINAL_QUEUE','utc':now(),'proof':proof});return
    write(folder/'status.json',{'state':state,'gate_id':config['gate_id'],'proof':proof,'watcher':identity(os.getpid()) if not once else None})
    if once:print(json.dumps({'state':state,'proof':proof},indent=2));return
   except Exception as e:
    write(folder/'status.json',{'state':'WAITING_WITH_ERROR','utc':now(),'error':repr(e),'traceback':traceback.format_exc(),'pause_preserved':True})
    if once:raise
   time.sleep(config['poll_seconds'])
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');a=p.parse_args();main(a.once)
