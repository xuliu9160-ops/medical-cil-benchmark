"""Append-only jobs in the existing sole scheduler, fixed physical GPU lanes."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import sys,subprocess
from pathlib import Path
from runtime import B,R,read,write,sha
Q=R/'independent_runs/coordination_20260919';prefix=B.name.replace('isbi_multiseed_','isbi_')
def qid(rid):return prefix+'_'+rid

def submit(job,preflight=False):
 name=job['run_id'];path=B/'configs'/f'{name}_job.json'
 if preflight:
  job={**job,'preflight':True};path=B/'configs'/f'{name}_preflight.json';write(path,job)
  ident=qid(name)+'_preflight';deps=[];complete=B/'preflight'/name/'verification.json';script='runtime.py'
 else:
  ident=qid(name);deps=[qid(x) for x in job.get('dependencies',[])];complete=B/'runs'/name/'verification.json'
  script='sfull.py' if job['kind'].startswith('sfull') else 'joint.py' if job['kind']=='joint' else 'runtime.py'
  if job['kind']=='t0':deps.append(qid(name)+'_preflight')
 q={'id':ident,'batch':prefix,'command':[str(R/'environment/venv/bin/python'),'-u','-B',str(B/'scripts'/script),str(path)],'cwd':job['code'],'env':{'PYTHONPATH':str(Path(job['code'])/'src'),'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[job['gpu']],'dependencies':deps,'priority':10000+job['priority']*100+(0 if preflight else 1 if job['kind'].endswith('t0') or job['kind']=='t0' else 5),'completion_file':str(complete),'completion_status':'COMPLETED','physical_gpu_uuid':job['gpu_uuid'],'scope':'ISBI user authorized fixed matrix'}
 out=B/'queue'/f'{ident}.json';write(out,q)
 subprocess.run([sys.executable,str(Q/'submit.py'),str(out)],check=True,stdout=subprocess.DEVNULL)
 return q
if __name__=='__main__':
 jobs=read(B/'cil_jobs.json')
 if sys.argv[1]=='preflight':jobs=[j for j in jobs if j['kind']=='t0' and j['family']=='four'];qs=[submit(j,True) for j in jobs]
 else:
  jobs+=read(B/'sfull_jobs.json')+read(B/'joint_jobs.json');qs=[]
  for j in jobs:
   if j['kind']=='t0':qs.append(submit(j,True))
   qs.append(submit(j))
  write(B/'all_jobs.json',jobs)
 write(B/'queue'/f'registration_{sys.argv[1]}.json',qs);print('registered',len(qs))
