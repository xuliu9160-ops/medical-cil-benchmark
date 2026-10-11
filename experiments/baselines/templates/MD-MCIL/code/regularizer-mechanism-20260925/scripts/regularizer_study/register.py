"""Atomically append two jobs to the existing shared registry, no controller."""
import fcntl
from common import *
def main():
 verify();assert read(STUDY/'evidence/cpu_gate.json')['status']=='PASS'
 assert read(STUDY/'evidence/mas_reference.json')['status']=='PASS'
 jobs=[]
 for method,gpu in [('ewc',0),('si',1)]:
  jobs.append(dict(id='regularizer_20260925_'+method,batch='regularizer_mechanism_20260925',command=[str(PYTHON),'-u','-B',str(CODE/'scripts/regularizer_study/lane.py'),'--method',method],cwd=str(CODE),env={'PYTHONPATH':str(CODE/'src')+':'+str(CODE/'scripts/regularizer_study'),'PYTHONDONTWRITEBYTECODE':'1'},dependencies=[],priority=-20000,allowed_gpus=[gpu],completion_file=str(STUDY/'queue'/f'{method}_completion.json'),completion_status='COMPLETED',code_release=str(STUDY/'code_release.json'),policy='user authorized next completed experiment boundary priority insertion; preserve all existing jobs; two bounded workers synchronize before release'))
 with (QUEUE/'registry.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  snapshot=read(QUEUE/'state.json');write(STUDY/'evidence/queue_at_registration.json',snapshot)
  for j in jobs:
   p=QUEUE/'jobs'/(j['id']+'.json')
   if p.exists():assert read(p)==j
   else:write(p,j)
 write(STUDY/'queue/jobs.json',jobs);event(kind='queue_registered',jobs=[j['id'] for j in jobs],priority=-20000)
 print(json.dumps({'registered':[j['id'] for j in jobs],'running_before':{k:v.get('gpu') for k,v in snapshot['jobs'].items() if v['status']=='RUNNING'},'controller':snapshot.get('controller')},indent=2))
if __name__=='__main__':main()
