"""The pending E CT source model executes complete T0-T3 under the increment."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import shutil,fcntl,datetime
from runtime import B,R,read,write,sha
Q=R/'independent_runs/coordination_20260919';rev=B/'revisions/20260928_increment';rid='isbi_four_Sfull_vanilla_native_3d_s2027'
with (Q/'registry.lock').open('a+') as f:
 fcntl.flock(f,fcntl.LOCK_EX);s=read(Q/'state.json')['jobs']['isbi_20260928T034920Z_'+rid];assert s['status'] in ['PENDING','WAITING']
 assert not (B/'runs'/rid/'status.json').exists()
 jp=B/'configs'/f'{rid}_job.json';j=read(jp);cp=__import__('pathlib').Path(j['config']);cfg=read(cp)
 for p in [jp,cp]:shutil.copy2(p,rev/'before/configs'/p.name)
 cfg['T0_model_reference']=cfg.pop('T0_import');assert cfg['T0_hash']=='950d9a44df74633666bb1c358823c1f77777bfcbb3c3c52677ebcc1617c3ab0e'
 j['t0_acquisition']='natural source-only original FT T0-T3 on GPU0; compare CT MAS T0 before T1';j['expected_t0_hash']=cfg['T0_hash'];write(cp,cfg);write(jp,j)
 for filename in ['all_jobs.json','sfull_jobs.json']:
  jobs=read(B/filename);jobs=[j if row['run_id']==rid else row for row in jobs];write(B/filename,jobs)
write(rev/'SFULL_CT_NATURAL_T0.json',{'run_id':rid,'old_acquisition':'import MAS CT T0 then T1-T3','new_acquisition':j['t0_acquisition'],'prior_queue_state':s['status'],'new_training_updates':27170,'T0_updates':9050,'expected_t0_hash':cfg['T0_hash'],'reason':'latest E table requires complete CT model rerun; unstarted, no work discarded','config_sha256':sha(cp)})
