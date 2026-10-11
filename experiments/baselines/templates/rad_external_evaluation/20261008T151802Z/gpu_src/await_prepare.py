"""Finite dependency wait for the already-running CPU cache build, then exec the inference pipeline."""
from gcommon import *
import select,fcntl
lock=(R/'queue/gpu/launch.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
write('queue/gpu/status.json',{'phase':'WAIT_CPU_INPUT_FINALIZATION','utc':utc(),'pid':os.getpid(),'training_updates':0,'auto_start_after_qualification':True,'finite_dependency_only':True})
try:
 try:fd=os.pidfd_open(int(sys.argv[1]))
 except ProcessLookupError:fd=None
 if fd is not None:
  ready,_,_=select.select([fd],[],[],1800);os.close(fd);assert ready,'CPU input finalization timeout; no GPU started'
 assert (R/'gpu_plan.frozen.json').exists() and read(R/'evidence/gpu/CXR_reuse_acceptance.json')['status']=='PASS','CPU preparation did not finish successfully'
 assert read(R/'evidence/gpu/statistics_integration_acceptance.json')['status']=='PASS'
 os.execve(sys.executable,[sys.executable,'-u','-B',str(R/'gpu_src/pipeline.py')],env(''))
except BaseException as exc:
 write('queue/gpu/dependency_failure.json',{'utc':utc(),'reason':str(exc),'GPU_started':False,'training_updates':0});raise
