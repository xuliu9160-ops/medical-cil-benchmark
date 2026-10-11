import sys,subprocess
from runtime import B,R,read,write
Q=R/'independent_runs/coordination_20260919';prefix=B.name.replace('isbi_multiseed_','isbi_');retries={r['original_job_id']:r['replacement_job_id'] for r in read(B/'queue/retries_r2.json')}
deps=[retries.get(prefix+'_'+j['run_id'],prefix+'_'+j['run_id']) for j in read(B/'all_jobs.json')]
j={'id':prefix+'_finalize','batch':prefix,'command':[str(R/'environment/venv/bin/python'),'-u','-B',str(B/'scripts/finalize.py')],'cwd':str(R),'env':{'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[0],'dependencies':deps,'priority':10999,'completion_file':str(B/'finalization.json'),'completion_status':'COMPLETED','scope':'CPU-only final budget/T0/metric validation and light evidence ZIP; CUDA hidden inside entry'}
p=B/'queue'/f'{j["id"]}.json';write(p,j);subprocess.run([sys.executable,str(Q/'submit.py'),str(p)],check=True)
