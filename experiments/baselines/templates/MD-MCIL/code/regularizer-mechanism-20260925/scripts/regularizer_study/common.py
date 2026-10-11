import os,json,hashlib,time,sys
from pathlib import Path
ROOT=Path('@WORKSPACE@/MD-MCIL')
STUDY=ROOT/'independent_runs/regularizer_mechanism_20260925T035000Z'
CODE=ROOT/'code/regularizer-mechanism-20260925'
PYTHON=ROOT/'environment/venv/bin/python'
QUEUE=ROOT/'independent_runs/coordination_20260919'
RUNS={'ewc':ROOT/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_ewc','mas':ROOT/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_mas','si':ROOT/'independent_runs/new_baselines_20260919/runs/additional_four_si_20260919_r1'}
TEMPLATE=ROOT/'independent_runs/new_baselines_20260919/plans/additional_four_si_20260919_r1.json'
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_name(p.name+f'.{os.getpid()}.partial');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def event(**d):
 import fcntl
 p=STUDY/'attempts.jsonl'
 with p.open('a') as f:
  fcntl.flock(f,fcntl.LOCK_EX);f.write(json.dumps(dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),**d))+'\n');f.flush();os.fsync(f.fileno())
def verify():
 from remcil.training.provenance import git_state
 g=git_state();r=read(STUDY/'code_release.json');assert not g['dirty'] and g['commit']==r['commit'],g
 for p,h in r['files'].items():assert sha(p)==h,p
 assert read(STUDY/'evidence/comparability.json')['status']=='PASS'

def make_plan(name,method,strength,variant='original'):
 from remcil.training.runner import RunPlan
 from remcil.training.provenance import git_state
 from remcil.methods.regularizer_study import build
 cfg=read(TEMPLATE);cfg['run'].update(run_id=name,output_dir=str(STUDY/'runs'),release_freeze=str(STUDY/'configs'/f'{name}_freeze.json'))
 planpath=STUDY/'configs'/f'{name}_plan.json';methodpath=STUDY/'configs'/f'{name}_method.json'
 if planpath.exists():assert read(planpath)==cfg
 else:write(planpath,cfg)
 desc={'method':method,'strength':strength,'variant':variant,'damping':.1 if method=='si' else None,'T0':str(RUNS[method]/'checkpoints/complete_T0.pt')}
 if methodpath.exists():assert read(methodpath)==desc
 else:write(methodpath,desc)
 p=RunPlan.from_json(planpath);m=build(method,strength,variant)
 freeze=dict(readiness='GO',budget_approval='User authorized <=10 incremental sequences, common T0 reuse; study_plan.md',git_commit=git_state()['commit'],protocol_sha256=p.spec.protocol_sha256,common_config_sha256=p.config.config_sha256,method_hyperparameters={m.name:m.describe()['hyperparameters']},data_config=p.data,execution={'allowed_cuda_visible_devices':['0','1']},plan_sha256=sha(planpath),method_sha256=sha(methodpath))
 fp=Path(cfg['run']['release_freeze'])
 if fp.exists():assert read(fp)==freeze
 else:write(fp,freeze)
 return planpath
