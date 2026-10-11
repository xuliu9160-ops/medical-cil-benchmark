from common import *
import time,traceback
PYTHON=str(P/'environment/venv/bin/python')
def main():
 lock=(R/'queue/analysis.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.nice(15);write(R/'queue/analysis_identity.json',{'pid':os.getpid(),'utc':utc()});env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','MPLCONFIGDIR':str(R/'tmp/mpl'),'TMPDIR':str(R/'tmp')}
 def run(script,args=(),force=False):
  tag=Path(script).stem+('_'+'_'.join(map(str,args)) if args else '');marker=R/'queue'/f'analysis_{tag}.json'
  if marker.exists() and read(marker).get('status')=='COMPLETE' and not force:return True
  start=time.monotonic();write(marker,{'status':'RUNNING','utc':utc(),'script':script,'args':args,'pid':os.getpid()})
  with (R/'logs'/f'{tag}.log').open('ab') as log:p=subprocess.run([PYTHON,'-B',str(R/'scripts'/script),*map(str,args)],cwd=R,env=env,stdout=log,stderr=subprocess.STDOUT)
  write(marker,{'status':'COMPLETE' if p.returncode==0 else 'FAILED','exit_code':p.returncode,'utc':utc(),'seconds':time.monotonic()-start,'script':script,'args':args});return p.returncode==0
 for script,args in [('selection_analysis.py',[14]),('clinical.py',[14]),('external_pairs.py',[]),('paired_pairs.py',[14]),('audit_budget.py',[]),('clinical_metrics.py',[14])]:run(script,args)
 run('family_pools.py');run('figures.py');run('deliver.py');run('package_round2.py')
 # A persistent completion dependency, not interactive background monitoring.
 while not (R/'outputs/T_completion.json').exists():time.sleep(30)
 if read(R/'outputs/T_completion.json')['status']=='COMPLETE':
  for script,args in [('selection_analysis.py',[20]),('paired_pairs.py',[20]),('clinical.py',[20]),('clinical_metrics.py',[20])]:run(script,args)
 else:write(R/'outputs/expanded_pool_pending.json',{'status':'BLOCKED_BY_INCOMPLETE_T','utc':utc(),'reason':'no incomplete20 pool selection; unaffected14/B2/S retained'})
 run('family_pools.py',force=True);run('figures.py',force=True);run('deliver.py',force=True);run('package_round2.py',force=True);write(R/'queue/analysis_finished.json',{'utc':utc(),'status':'TERMINAL; inspect per-module completion and failures'})
if __name__=='__main__':main()
