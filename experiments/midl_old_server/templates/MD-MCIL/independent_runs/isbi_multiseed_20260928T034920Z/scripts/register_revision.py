"""Append precisely two additional models and the revised final dependency fence."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import sys,subprocess
from runtime import B,R,read,write
from register import submit
rev=B/'revisions/20260928_increment';a=read(rev/'applied.json')
assert read(B/'evidence/REVISION_T0_AUDIT.json')['status']=='PASS'
assert read(B/'evidence/REVISION_LIVE_AUDIT.json')['status']=='PASS'
assert read(B/'evidence/REVISION_EWC_LOAD_CHECK.json')['status']=='PASS'
qs=[]
for rid in a['new_runs']:
 j=read(B/'configs'/f'{rid}_job.json');qs.append(submit(j))
Q=R/'independent_runs/coordination_20260919';prefix=B.name.replace('isbi_multiseed_','isbi_');retry={r['original_job_id']:r['replacement_job_id'] for r in read(B/'queue/retries_r2.json')};deps=[retry.get(prefix+'_'+j['run_id'],prefix+'_'+j['run_id']) for j in read(B/'all_jobs.json')]
f=read(B/'queue'/f'{prefix}_finalize.json');f.update(id=prefix+'_finalize_increment',dependencies=deps,scope='User increment: all 80 required sequences, 12 common T0 dependencies and one retained redundant run; CPU final verification and evidence package')
path=B/'queue'/f'{f["id"]}.json';write(path,f);subprocess.run([sys.executable,str(Q/'submit.py'),str(path)],check=True);qs.append(f)
write(rev/'registered_jobs.json',qs);a['queue_registration']='APPENDED_TO_EXISTING_SOLE_QUEUE';a['added_queue_ids']=[q['id'] for q in qs];write(rev/'applied.json',a)
print('Added 2 model jobs + revised finalization fence; no existing job cancelled or removed')
