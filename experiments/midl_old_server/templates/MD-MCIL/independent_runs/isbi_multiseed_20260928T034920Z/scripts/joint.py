import sys,copy
from pathlib import Path
from runtime import B,R,read,write,sha,gpu_check
CODE=R/'code/joint-references';sys.path.insert(0,str(CODE/'src'))
from remcil.references import joint as historical
# Only the predeclared matched-budget endpoint is authorized in this round.
# Original schedule, optimizer, union supervision, initialization and evaluator
# are unchanged. No data-dependent extension or checkpoint selection is run.
historical.extension_decision=lambda curve,threshold:False

def prepare():
 jobs=[];old=read(R/'experiments/formal/formal_joint_four_stage_s2027_20260913_r1/resolved_config.json')
 for row in read(B/'models.json'):
  if row['system']!='U' or row['method']!='joint':continue
  s=row['seed'];rid=row['run_id'];cfg=copy.deepcopy(old);cfg.update(run_id=rid,run_root=row['run_root'],gpu=row['gpu'],original_plan=str(B/'configs'/f'isbi_four_U_vanilla_all_s{s}_plan.json'),max_steps=old['matched_steps'])
  cfg['extension']={**old['extension'],'execution_in_this_round':'disabled by explicit user fixed budget; only matched 27170 update endpoint'}
  cfg['initialization']=f'scratch from model/head seed {s}; full 18-row head from update zero'
  path=B/'configs'/f'{rid}_joint.json';write(path,cfg)
  j={**row,'kind':'joint','config':str(path),'dependencies':[],'gpu_uuid':'@GPU0_UUID@' if row['gpu']==0 else '@GPU1_UUID@','expected_updates':[27170]}
  write(B/'configs'/f'{rid}_job.json',j);jobs.append(j)
 write(B/'joint_jobs.json',jobs)
def run(path):
 j=read(path);physical=gpu_check(j);root=Path(j['run_root']);r=historical.JointRunner(j['config']);r.run(resume=(root/'status.json').exists())
 status=read(root/'status.json');assert status['status']=='COMPLETED' and status['total_updates']==27170
 write(root/'gpu_identity.json',physical);write(root/'verification.json',{'status':'COMPLETED','job':j['run_id'],'updates':27170,'physical_gpu':physical,'checkpoint':'matched.pt','selection':'fixed last step'})
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(sys.argv[1])
