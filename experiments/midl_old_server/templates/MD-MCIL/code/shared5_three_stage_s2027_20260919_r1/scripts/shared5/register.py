"""Freeze and atomically append this suite to the existing scheduler. No controller."""
import fcntl,os,subprocess,sys,tarfile
from common import *
from remcil.training.runner import RunPlan
from remcil.training.provenance import git_state,validate_freeze,run_identity
from remcil.compensation.t0 import SharedT0,T0Config
from remcil.cli.registry import entry_for

def main():
 assert read(SUITE/'evidence/cpu_checks.json')['status']=='PASS'
 assert read(SUITE/'evidence/metadata_checks.json')['status']=='PASS'
 assert read(SUITE/'results/preview/render_check.json')['status']=='PASS'
 assert (SUITE/'initialization/initial_hashes.json').exists()
 git=git_state();assert git['commit'] and not git['dirty'],git
 for m in ['shared_t0','vanilla','lwf','mas']:
  plan=RunPlan.from_json(SUITE/'configs'/f'{m}_plan.json')
  adapter=SharedT0(T0Config.from_dict(read(SUITE/'configs/shared_t0_method.json'))) if m=='shared_t0' else entry_for(m).from_dict(method_config(m))
  freeze={'git_commit':git['commit'],'protocol_sha256':plan.spec.protocol_sha256,'common_config_sha256':plan.config.config_sha256,'method_hyperparameters':{m:adapter.describe()['hyperparameters']},'readiness':'GO','budget_approval':'User authorized Shared5 seed2027; 9050 updates/stage; GPU preflight required by DAG','data_config':plan.data,'execution':{'allowed_cuda_visible_devices':['0','1']}}
  write(Path(plan.config.release_freeze),freeze)
  # Formal admission data scan remains inside queued GPU preflight. CPU freeze identity check.
  os.environ['CUDA_VISIBLE_DEVICES']='0';validate_freeze(plan.config.release_freeze,run_identity(plan.spec,plan.config,adapter,plan.data));os.environ['CUDA_VISIBLE_DEVICES']=''
 jfiles=[SUITE/'configs/joint.json',SUITE/'configs/shared_t0_plan.json',SUITE/'data/protocol.json']+list((SUITE/'data').glob('*joint.jsonl'))
 write(SUITE/'configs/joint_freeze.json',{'git_commit':git['commit'],'files':{str(p):sha(p) for p in jfiles},'budget':27150,'checkpoint_selection':'fixed matched only'})
 files=[p for base in [CODE/'src',CODE/'scripts',CODE/'configs',SUITE/'configs',SUITE/'data'] for p in base.rglob('*') if p.is_file() and '__pycache__' not in str(p)]
 files +=[SUITE/'initialization/initial_hashes.json',SUITE/'protocol_spec.md',SUITE/'comparison_plan.md']
 release={'git_commit':git['commit'],'base_commit':read(SUITE/'location.json')['base_commit'],'code_root':str(CODE),'files':{str(p):sha(p) for p in files},'no_shared_core_algorithm_edits':True,'audited_core_comparison':str(SUITE/'evidence/core_code_comparison.json')}
 write(SUITE/'code_release.json',release)
 with (SUITE/'code_snapshot.tar').open('wb') as f:subprocess.run(['git','-C',str(CODE),'archive','HEAD'],stdout=f,check=True)
 py=str(ROOT/'environment/venv/bin/python');prefix='shared5_s2027_r1_'
 def jid(task):return prefix+task
 jobs=[]
 def job(task,command,deps,completion,kind,priority):
  row={'id':jid(task),'batch':'shared5_three_stage_s2027','command':[py,'-u','-B',*command],'cwd':str(CODE),'env':{'PYTHONPATH':str(CODE/'src'),'PYTHONDONTWRITEBYTECODE':'1'},'dependencies':list(dict.fromkeys(DEPS+deps)),'priority':priority,'allowed_gpus':[0,1],'completion_file':str(completion),'completion_status':'COMPLETED','code_release':str(SUITE/'code_release.json'),'code_release_sha256':sha(SUITE/'code_release.json'),'protocol_sha256':read(SUITE/'suite.json')['protocol_sha256'],'kind':kind,'full_sequence':task in ['vanilla','lwf','mas'],'retry_policy':'no automatic performance retries; engineering recovery uses explicit immutable resubmission and existing resume state'}
  jobs.append(row);write(SUITE/'queue'/f'{row["id"]}.json',row)
 job('barrier',[str(CODE/'scripts/shared5/gate.py')],[],SUITE/'queue/barrier_complete.json','cpu_barrier',3000)
 job('preflight',[str(CODE/'scripts/shared5/worker.py'),'preflight'],[jid('barrier')],SUITE/'evidence/gpu_preflight.json','gpu_preflight',3010)
 for m in ['shared_t0','joint','vanilla','lwf','mas']:
  deps=[jid('preflight')]+([jid('shared_t0')] if m in ['vanilla','lwf','mas'] else [])
  job(m,[str(CODE/'scripts/shared5/worker.py'),m],deps,runroot(m)/'status.json','gpu_training_and_evaluation',3020 if m in ['shared_t0','joint'] else 3030)
 job('report',[str(CODE/'scripts/shared5/report.py'),'--require-complete'],[jid(m) for m in ['vanilla','lwf','mas','joint']],SUITE/'results/completion.json','cpu_evaluation_and_figures',3100)
 with (COORD/'registry.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for row in jobs:
   p=COORD/'jobs'/f'{row["id"]}.json'
   if p.exists():assert read(p)==row,'immutable duplicate mismatch'
  for row in jobs:
   p=COORD/'jobs'/f'{row["id"]}.json'
   if not p.exists():write(p,row)
  current={p.stem:read(p) for p in (COORD/'jobs').glob('*.json')}
  missing=[d for d in DEPS if d not in current]
  manifest={'status':'waiting-dependencies','task_group':'shared5_three_stage_s2027','scheduler':str(COORD/'scheduler.py'),'authoritative_runtime_state':str(COORD/'state.json'),'authoritative_attempt_logs':str(COORD/'logs'),'required_closed_groups':DEPS,'missing_closure_ids_at_registration':missing,'experiments':4,'physical_jobs':len(jobs),'gpu_jobs':6,'jobs':[{**r,'status':'waiting-dependencies','gpu':None,'exit_code':None} for r in jobs],'upstream_groups':{name:{'preparation':read(COORD/f'{name}_preparation.json')} for name in ['mas','new_baselines','unified_vs_separate']}}
  write(SUITE/'queue_manifest.json',manifest)
  write(COORD/'shared5_preparation.json',{'status':'waiting-dependencies','suite':str(SUITE),'job_ids':[j['id'] for j in jobs],'required_closed_groups':DEPS,'missing_closure_ids':missing,'gpu_jobs_started':0,'shared_scheduler_only':True,'assistant_monitoring':False,'closure_contract':str(SUITE/'queue/README.md')})
 # Third-group closeout must be owner-triggered after a real closure file exists.
 uvs_ids=[k for k in current if k.startswith('uvs_')]
 template={'id':DEPS[2],'batch':'unified_vs_separate_closeout','command':[py,'-B',str(CODE/'scripts/shared5/gate.py'),'--close-uvs'],'cwd':str(CODE),'env':{'PYTHONPATH':str(CODE/'src')},'dependencies':DEPS[:2]+sorted(uvs_ids),'priority':2990,'completion_file':str(SUITE/'queue/uvs_closeout_accepted.json'),'completion_status':'COMPLETED'}
 write(SUITE/'queue/closed_unified_vs_separate_20260919.template.json',template)
 write(SUITE/'queue_registration.json',{'status':'REGISTERED_WAITING_DEPENDENCIES','job_ids':[j['id'] for j in jobs],'missing_closure_ids':missing,'single_scheduler_owner':read(COORD/'owner.json'),'no_new_controller':True,'code_commit':git['commit']})
 print(json.dumps({'jobs':len(jobs),'status':'waiting-dependencies','missing_closure_ids':missing,'commit':git['commit']},indent=2))
if __name__=='__main__':main()
