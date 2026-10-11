"""Append six MAS jobs, six CPU pairs and one v2 finalizer to sole registry."""
import os,sys,subprocess,fcntl
from runtime import B,R,read,write
V=B/'revisions/isbi_v2_20261003';Q=R/'independent_runs/coordination_20260919';prefix='isbi_20260928T034920Z';py=str(R/'environment/venv/bin/python')
assert read(V/'MAS_T0_AUDIT.json')['status']=='PASS'
retry={r['original_job_id']:r['replacement_job_id'] for r in read(B/'queue/retries_r2.json')}
def qid(r):return retry.get(prefix+'_'+r,prefix+'_'+r)
def submit(q):
 p=B/'queue'/f"{q['id']}.json";write(p,q);subprocess.run([sys.executable,str(Q/'submit.py'),str(p)],check=True,stdout=subprocess.DEVNULL)
qs=[]
for j in read(V/'new_jobs.json'):
 subprocess.run([py,'-B',str(B/'scripts/runtime_mas_v2.py'),str(B/'configs'/f"{j['run_id']}_job.json"),'--prepare'],env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'},cwd=j['code'],check=True)
 q={'id':qid(j['run_id']),'batch':prefix,'command':[py,'-u','-B',str(B/'scripts/runtime_mas_v2.py'),str(B/'configs'/f"{j['run_id']}_job.json")],'cwd':j['code'],'env':{'PYTHONPATH':str(__import__('pathlib').Path(j['code'])/'src'),'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[j['gpu']],'dependencies':[],'priority':10105,'completion_file':str(B/'runs'/j['run_id']/'verification.json'),'physical_gpu_uuid':j['gpu_uuid'],'scope':'ISBI v2 formal MAS strength; complete T0 audited; 18120 new updates'}
 submit(q);qs.append(q)
 bq={'id':prefix+f"_bootstrap_s{j['seed']}_{str(j['lambda_mas']).replace('.','p')}",'batch':prefix,'resource':'cpu','command':[py,'-u','-B',str(B/'scripts/bootstrap_v2.py'),'--seed',str(j['seed']),'--tag',str(j['lambda_mas']).replace('.','p')],'cwd':str(R),'env':{'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[],'dependencies':[q['id']]+([qid(f"isbi_four_U_mas_all_s{j['seed']}")] if j['seed']!=2027 else []),'priority':10305,'completion_file':str(B/'derived/bootstrap_v2'/f"s{j['seed']}_{str(j['lambda_mas']).replace('.','p')}_verification.json"),'scope':'CPU only; 1000 paired patient resamples; CXR Cardiomegaly final AUROC difference'}
 submit(bq);qs.append(bq)
f={'id':prefix+'_finalize_v2','batch':prefix,'resource':'cpu','command':[py,'-u','-B',str(B/'scripts/finalize_v2.py')],'cwd':str(R),'env':{'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[],'dependencies':list(dict.fromkeys([qid(j['run_id']) for j in read(B/'all_jobs.json')]+[x['id'] for x in qs if x.get('resource')=='cpu'])),'priority':10400,'completion_file':str(B/'finalization_v2.json'),'scope':'ISBI v2 55/61/69/23 plus six bootstrap rows verified evidence'}
submit(f);qs.append(f);write(V/'registered_jobs.json',qs)
with (Q/'registry.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);d=read(Q/'BATCH_PAUSES.json');d[prefix].update(paused=False,reason='ISBI v2 applied: 25 comparisons and 2 delayed T0 cancelled; 6 formal MAS strengths registered');write(Q/'BATCH_PAUSES.json',d)
a=read(V/'applied.json');a.update(stage='APPLIED_AND_QUEUE_RELEASED',registered_ids=[q['id'] for q in qs]);write(V/'applied.json',a);print('Registered',len(qs),'jobs; sole queue released')
