"""Acceptance gates only: no change to training math or RNG."""
from pathlib import Path
from runtime import B,read,write
FIXED={('four',2027):'8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59',('four',2028):'724be1c0baecfe6a0c3591f24046ab629612c649a967f858578600cc4cabd81e',('four',2029):'6346f2563960a8216863c262cc22dfa95144f45a28839cdfd72c2facbc6dbb00',('shared5',2027):'4745005aabf5b9cf99282aeae067941847a211139f11b9d7088fa2224635b9db'}
def check_t0(job,actual,root):
 if job.get('method') in ['joint','rebll','rldam']:return
 family=job['family'];family='four' if family=='three' else family
 if job.get('reproduction_mode')=='local':
  expected=job.get('expected_t0_hash')
  local=Path(root)/'local_T0_identity.json'
  if job.get('kind')=='t0' or (job.get('kind')=='native_t0' and job.get('local_reference_producer')):
   if local.exists():expected=read(local)['model_tensor_sha256']
   else:
    if expected:raise RuntimeError('New collection must not reuse a historical expected hash')
    write(local,{'model_tensor_sha256':actual,'seed':job['seed'],'family':family,'identity':'new local fixed-budget T0; not historical result identity'})
    expected=actual
  elif not expected:
   raise RuntimeError('Bind a verified local T0 identity before preparing continuation')
 else:
  expected=job.get('expected_t0_hash') or FIXED.get((family,job['seed']))
 if not expected and (job.get('t0_source') or job.get('t0_model_reference')):
  expected=read(Path(job.get('t0_source') or job['t0_model_reference']).parent.parent/'reports/stage_T0.json')['canonical_model_state_sha256']
 if expected:
  proof={'status':'PASS' if actual==expected else 'BLOCKED_T0_MISMATCH','expected':expected,'actual':actual,'run_id':job['run_id'],'rule':'must pass before subsequent new stage; no retargeting/retries based on score'}
  write(Path(root)/'revision_T0_acceptance.json',proof)
  if actual!=expected:
   write(B/'quarantine'/f'{job["run_id"]}.json',proof)
   raise RuntimeError('T0 model tensor mismatch: subsequent stages blocked for '+job['run_id'])
