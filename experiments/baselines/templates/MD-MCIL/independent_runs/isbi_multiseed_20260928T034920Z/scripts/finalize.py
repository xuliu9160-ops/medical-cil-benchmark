"""Final queue step: verify actual completed chains before producing final ZIP."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import os,sys,subprocess
os.environ['CUDA_VISIBLE_DEVICES']=''
from pathlib import Path
from runtime import B,R,read,write

def main():
 # Both historical and revision finalizers serialize and validate the current full manifest.
 import fcntl
 lock=(B/'finalization.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX)
 if (B/'finalization.json').exists():
  prior=read(B/'finalization.json')
  if prior.get('status')=='COMPLETED' and prior.get('manifest_sha256')==__import__('runtime').sha(B/'all_jobs.json'):return
 jobs=read(B/'all_jobs.json');proof=[]
 for j in jobs:
  root=B/'runs'/j['run_id'];v=read(root/'verification.json');assert v['status']=='COMPLETED'
  assert not (B/'quarantine'/f'{j["run_id"]}.json').exists(), 'quarantined result cannot be finalized'
  if j['kind'] in ['cil','t0']:
   stages=['T0'] if j['kind']=='t0' else ['T'+str(i) for i in range(len(j['expected_updates']))]
   for stage,n in zip(stages,j['expected_updates']):
    r=read(root/'reports'/f'stage_{stage}.json');assert r['optimizer_steps']==n
    assert (root/'metrics'/f'test_{stage}_per_class.json').exists()
   if j.get('t0_source'):
    a=read(root/'t0_adoption.json');actual=read(root/'reports/stage_T0.json')['canonical_model_state_sha256'];assert a.get('model_tensor_sha256',a.get('actual_model_state_sha256'))==actual
   from revision_guards import check_t0
   check_t0(j,read(root/'reports/stage_T0.json')['canonical_model_state_sha256'],root)
   proof.append({'run_id':j['run_id'],'fixed_budget_and_complete_stages':True})
  elif j['kind'].startswith('sfull'):
   cfg=read(j['config']);updates=read(root/'status.json')['totals']['updates'];want=18120 if cfg.get('T0_import') else sum(j['expected_updates']);assert updates==want,(j['run_id'],updates,want)
   if cfg.get('T0_hash'):assert read(root/'resources/T0.json')['model_sha256']==cfg['T0_hash']
   if cfg.get('T0_import'):
    assert read(root/'resources/T0.json')['model_sha256']==read(root/'t0_adoption.json')['model_tensor_sha256']
   proof.append({'run_id':j['run_id'],'actual_new_updates':updates,'expected_new_updates':want})
  else:assert read(root/'status.json')['total_updates']==27170
 # No favorable-outcome condition appears in the final evidence gates.
 write(B/'evidence/FINAL_CHECKPOINT_VALIDATION.json',{'status':'PASS','runs':proof})
 subprocess.run([sys.executable,str(B/'scripts/report.py')],check=True)
 subprocess.run([sys.executable,str(B/'scripts/asset_fingerprints.py')],check=True)
 from report import package
 package()
 c=read(B/'completion.json');assert c['status']=='COMPLETED' and c['all_requested_tables_figures_have_three_seeds']
 write(B/'finalization.json',{'status':'COMPLETED','manifest_sha256':__import__('runtime').sha(B/'all_jobs.json'),'completion':str(B/'completion.json'),'zip':str(B.parent/(B.name+'_evidence.zip'))})
if __name__=='__main__':main()
