"""One-shot runtime view; does not poll, launch, modify or close upstream jobs."""
from common import *
import fcntl

def snapshot():
 with (SUITE/'queue/manifest.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  p=SUITE/'queue_manifest.json'
  if not p.exists():return
  manifest=read(p);state=read(COORD/'state.json')
  for job in manifest['jobs']:
   live=state['jobs'].get(job['id'],{})
   job.update({k:live.get(k) for k in ['status','gpu','attempt','exit_code','reason','error','started','finished']})
   runtime=SUITE/'queue/runtime'/f'{job["id"]}.json'
   if runtime.exists():job['worker_evidence']=read(runtime)
  manifest['scheduler_status']=state['status'];manifest['scheduler_updated']=state.get('updated');manifest['snapshot_note']='Exact scheduler snapshot; future state is authoritative in shared scheduler state.json. No background monitor.'
  write(p,manifest)
 return manifest
if __name__=='__main__':
 m=snapshot();print(json.dumps({'jobs':[{k:j.get(k) for k in ['id','status','gpu','exit_code']} for j in m['jobs']]},indent=2))
