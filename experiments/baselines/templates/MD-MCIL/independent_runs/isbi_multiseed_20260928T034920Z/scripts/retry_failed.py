import sys,subprocess,time
from runtime import B,R,read,write
Q=R/'independent_runs/coordination_20260919';prefix=B.name.replace('isbi_multiseed_','isbi_');state=read(Q/'state.json')['jobs'];retry={}
for jid,s in state.items():
 if jid.startswith(prefix) and s['status'] in ['FAILED','BLOCKED']:
  retry[jid]=jid+'_r2'
records=[]
for jid,new in retry.items():
 j=read(Q/'jobs'/f'{jid}.json');j['id']=new;j['dependencies']=[retry.get(d,d) for d in j.get('dependencies',[])];j['retry_of']=jid;j['retry_reason']='T0 producer used two run-lock instances; fixed to one reentrant lock, zero formal updates in failed attempts'
 p=B/'queue'/f'{new}.json';write(p,j);subprocess.run([sys.executable,str(Q/'submit.py'),str(p)],check=True,stdout=subprocess.DEVNULL);records.append({'original_job_id':jid,'replacement_job_id':new,'run_path':str(__import__('pathlib').Path(j['completion_file']).parent),'reason':j['retry_reason']})
write(B/'queue/retries_r2.json',records);print('retry jobs registered:',len(records))
