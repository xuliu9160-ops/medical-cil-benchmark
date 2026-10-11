"""Single-instance finite task runner. No resource polling, daemon or training."""
import argparse,fcntl,subprocess,sys,time,os,traceback
from runtime import *
def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['accept','full']);args=ap.parse_args();start=time.monotonic()
 lock=open(R/'queue/controller.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 write('queue/controller_identity.json',{'pid':os.getpid(),'start':Path('/proc/self/stat').read_text().split()[21],'mode':args.mode,'utc':utc(),'training_updates':0})
 leases=[]
 try:
  for i in [0,1]:
   f=open(COORD/f'gpu{i}.lock','r+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);leases.append(f)
  write(f'evidence/{args.mode}_lease.json',{'utc':utc(),'GPUs':read(R/'technical_plan.json')['GPUs'],'lock_acquired':[str(COORD/f'gpu{i}.lock') for i in [0,1]],'contents_modified':False,'resource_wait':False})
  processes=[]
  for g in read(R/'technical_plan.json')['GPUs']:
   log=open(R/f'logs/{args.mode}_gpu{g["index"]}.log','a');p=subprocess.Popen([sys.executable,'-B',str(R/'src/worker.py'),'accept' if args.mode=='accept' else 'infer',str(g['index'])],env=env(g['uuid']),stdout=log,stderr=subprocess.STDOUT);processes.append((g['index'],p,log))
  codes={i:p.wait() for i,p,log in processes}
  for _,_,log in processes:log.close()
  write(f'queue/{args.mode}_workers.json',{'utc':utc(),'exit_codes':codes,'seconds':time.monotonic()-start,'training_updates':0})
 finally:
  for f in leases:f.close()
 if args.mode=='accept':
  passed=all(c==0 for c in codes.values()) and all(read(R/f'evidence/GPU{i}_acceptance.json')['status']=='PASS' for i in [0,1]);print('TECHNICAL_ACCEPTANCE',passed,flush=True)
  if not passed:raise SystemExit(2)
  return
 # Acceptance of matrix is based on records and hashes, not return codes alone.
 tasks=read(R/'queue/tasks.json');missing=[t['task_id'] for t in tasks if not (R/f'queue/{t["task_id"]}.json').exists() or read(R/f'queue/{t["task_id"]}.json')['status']!='COMPLETE']
 if missing:
  write('completion.json',{'status':'INFERENCE_PARTIAL_NEEDS_REPAIR','missing_groups':missing,'utc':utc(),'training_updates':0});return
 for script in ['analyze.py','deliver.py']:
  with open(R/'logs'/script.replace('.py','.log'),'a') as log:
   code=subprocess.call([sys.executable,'-B',str(R/'src'/script)],env=env(''),stdout=log,stderr=subprocess.STDOUT)
  if code:
   write('queue/pipeline_failure.json',{'script':script,'exit_code':code,'utc':utc(),'inference_preserved':True});raise SystemExit(code)
 print('FINITE_PIPELINE_COMPLETED_AND_EXITING',flush=True)
if __name__=='__main__':main()
