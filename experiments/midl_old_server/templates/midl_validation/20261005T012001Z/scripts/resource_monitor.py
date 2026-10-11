from common import *
import time
while True:
 try:
  now=utc();gpu=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,utilization.gpu,memory.used,temperature.gpu','--format=csv,noheader'],text=True).strip().splitlines();state=read(R/'status.json');row={'utc':now,'GPUs':gpu,'active_job':state.get('active_job'),'worker_pid':state.get('worker_pid'),'loadavg':Path('/proc/loadavg').read_text().strip()}
  with (R/'logs/resources.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
  if state.get('status') in ['TRAINING_PHASE_FINISHED','ERROR']:break
 except Exception as e:
  event(kind='monitor_error',error=repr(e))
 time.sleep(30)
