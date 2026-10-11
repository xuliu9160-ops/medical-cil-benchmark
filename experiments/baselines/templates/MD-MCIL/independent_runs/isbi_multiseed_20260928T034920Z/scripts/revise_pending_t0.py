"""Change only unstarted jobs lacking prepared method state to natural T0."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import datetime,fcntl,shutil
from pathlib import Path
from runtime import B,R,read,write,sha
Q=R/'independent_runs/coordination_20260919';rev=B/'revisions/20260928_increment';rows=[]
jobs=read(B/'all_jobs.json');retry={r['original_job_id']:r['replacement_job_id'] for r in read(B/'queue/retries_r2.json')}
with (Q/'registry.lock').open('a+') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX);state=read(Q/'state.json')['jobs']
 for j in jobs:
  if j['kind']!='cil' or j['method'] in ['rebll','rldam']:continue
  # The two explicitly added imports retain their mandated original mechanisms.
  if j['run_id'] in ['isbi_four_U_ewc_all_s2027','isbi_shared5_U_vanilla_all_s2027']:continue
  key='isbi_20260928T034920Z_'+j['run_id'];key=retry.get(key,key);st=state.get(key,{}).get('status')
  if st not in ['PENDING','WAITING']:continue
  needs_natural=(j['seed']==2027 or (j.get('state_mode')=='boundary' and j['method']!='vanilla'))
  if not needs_natural:continue
  root=B/'runs'/j['run_id'];assert not (root/'checkpoints').exists(),j['run_id']
  old=dict(j);path=B/'configs'/f'{j["run_id"]}_job.json';dest=rev/'before/configs'/path.name;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
  j['t0_model_reference']=j.pop('t0_source');j['t0_reference_plan']=j.pop('t0_source_plan');j['prior_state_mode']=j.pop('state_mode');j.pop('t0_state_source',None)
  j['t0_acquisition']='natural original-method T0 on fixed target GPU; model hash gate before T1';j['expected_t0_hash']=old.get('expected_t0_hash')
  if not j['expected_t0_hash'] and j['family'] in ['four','three']:
   j['expected_t0_hash']={2028:'724be1c0baecfe6a0c3591f24046ab629612c649a967f858578600cc4cabd81e',2029:'6346f2563960a8216863c262cc22dfa95144f45a28839cdfd72c2facbc6dbb00'}[j['seed']]
  write(path,j);rows.append({'run_id':j['run_id'],'queue_job_id':key,'status_at_change':st,'old_job_sha256':sha(dest),'new_job_sha256':sha(path),'old_acquisition':old['state_mode'],'new_acquisition':j['t0_acquisition'],'prior_model_source_retained_as_acceptance_reference':j['t0_model_reference'],'additional_T0_updates':j['expected_updates'][0],'no_prior_training_or_checkpoints':True})
 write(B/'all_jobs.json',jobs)
 write(B/'cil_jobs.json',[next((x for x in jobs if x['run_id']==j['run_id']),j) for j in read(B/'cil_jobs.json')])
write(rev/'NATURAL_T0_TRANSITIONS.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'changes':rows,'count':len(rows),'additional_T0_updates':sum(r['additional_T0_updates'] for r in rows),'no_running_or_completed_jobs_changed':True})
print('Unstarted natural T0 transitions',len(rows))
for row in rows:print(row['run_id'])
