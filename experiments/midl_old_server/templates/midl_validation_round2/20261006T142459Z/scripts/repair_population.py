from common import *
import time
lock=(R/'queue/population_repair.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.nice(15)
for script,args in [('paired_pairs.py',['14']),('audit_budget.py',[]),('figures.py',[]),('deliver.py',[]),('package_round2.py',[])]:
 start=__import__('time').monotonic();tag=Path(script).stem+('_'+'_'.join(args) if args else '');marker=R/'queue'/f'analysis_{tag}.json';write(marker,{'status':'RUNNING','script':script,'args':args,'utc':utc(),'repair':'full_source_patient_population'})
 with (R/'logs'/f'{tag}_population_v2.log').open('ab') as log:p=subprocess.run([sys.executable,'-B',str(R/'scripts'/script),*args],cwd=R,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MPLCONFIGDIR':str(R/'tmp/mpl')},stdout=log,stderr=subprocess.STDOUT)
 write(marker,{'status':'COMPLETE' if p.returncode==0 else 'FAILED','script':script,'args':args,'utc':utc(),'seconds':time.monotonic()-start,'repair':'full_source_patient_population'});assert p.returncode==0,script
p=R/'evidence/statistical_population_repair.json';d=read(p);d.update(status='COMPLETE_RECOMPUTED',completed_utc=utc());write(p,d)
