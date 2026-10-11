"""Single finite owner for this twelve-slot supplement only."""
import fcntl,subprocess,time,traceback
from locations import *
def main():
 lock=(R/'queue/controller.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (R/'completion.json').exists() and read(R/'completion.json')['status']=='COMPLETE':return
 start=time.monotonic();write('queue/controller.json',{'status':'RUNNING','utc':utc(),'pid':os.getpid(),'finite_scope':'12 authorized slots; no training or resource watcher'})
 try:
  for script in ['infer.py','analyze.py']:
   with (R/'logs'/f'{script}.log').open('a') as log:
    subprocess.run([sys.executable,'-u','-B',str(R/'src'/script)],env=env(read(R/'freeze.json')['device']['uuid'] if script=='infer.py' else ''),stdout=log,stderr=subprocess.STDOUT,check=True)
  write('queue/controller.json',{'status':'INFERENCE_AND_STATISTICS_COMPLETE','utc':utc(),'seconds':time.monotonic()-start,'GPU_released':True,'queue_exits':True,'packaging':'separate CPU delivery step'})
 except Exception as ex:
  write('queue/pipeline_failure.json',{'utc':utc(),'error':str(ex),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
