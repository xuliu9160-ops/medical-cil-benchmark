from common import *
import time,traceback
lock=open(R/'postprocess.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
write(R/'postprocess_identity.json',{'pid':os.getpid(),'start_ticks':Path('/proc/self/stat').read_text().rsplit(') ',1)[1].split()[19],'utc':utc()})
def run(script,gpu=False):
 env=dict(os.environ,CUDA_VISIBLE_DEVICES=UUID if gpu else '',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',CUBLAS_WORKSPACE_CONFIG=':4096:8',TMPDIR=str(R/'tmp'),XDG_CACHE_HOME=str(R/'cache'),CUDA_CACHE_PATH=str(R/'cache/cuda'),MPLCONFIGDIR=str(R/'cache/mpl'))
 with (R/'logs'/f'{script}_post.log').open('a') as f:
  c=subprocess.Popen([sys.executable,'-B',str(R/'scripts'/f'{script}.py')],env=env,cwd=R,stdout=f,stderr=subprocess.STDOUT);event(kind='postprocess_start',script=script,pid=c.pid)
  while c.poll() is None:time.sleep(10)
 event(kind='postprocess_end',script=script,exit_code=c.returncode);return c.returncode
try:
 while True:
  b=read(R/'outputs/B_status.json') if (R/'outputs/B_status.json').exists() else {};c=read(R/'status.json')
  if b.get('status')=='COMPLETE_VALIDATION_TEST_WAITING_ASSET' and not (R/'outputs/B_completion.json').exists():
   if run('finish_b'):raise RuntimeError('B final aggregation failed')
  if c.get('status')=='TRAINING_PHASE_FINISHED' and not (R/'outputs/C_completion.json').exists():
   jobs=read(R/'configs/c_matrix.json')
   if not all((R/'runs'/j['name']/'verification.json').exists() for j in jobs):write(R/'outputs/C_postprocess_status.json',{'status':'ERROR','reason':'unfinished C training; no test opened'});break
   if not (R/'development_gate.json').exists() and run('c_gate'):raise RuntimeError('dev gate failed')
   if not (R/'outputs/C_test_status.json').exists():
    apps=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
    if apps:time.sleep(30);continue
    if run('c_test',gpu=True):raise RuntimeError('post-gate test failed')
   if run('finish_c'):raise RuntimeError('C final aggregation failed')
  if (R/'outputs/B_completion.json').exists() and (R/'outputs/C_completion.json').exists():
   if run('report'):raise RuntimeError('report failed')
   if run('package'):raise RuntimeError('package failed')
   write(R/'postprocess_completion.json',{'status':'COMPLETE','utc':utc()});break
  time.sleep(30)
except Exception:
 write(R/'postprocess_error.json',{'status':'ERROR','utc':utc(),'traceback':traceback.format_exc()});raise
