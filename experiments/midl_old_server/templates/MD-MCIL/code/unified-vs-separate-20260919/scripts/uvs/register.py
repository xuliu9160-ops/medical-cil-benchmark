"""Append this batch only, through the existing locked submit interface."""
import json,subprocess,sys
from pathlib import Path
from remcil.training.runner import _write_json
from separate import sha
ROOT=Path('@WORKSPACE@/MD-MCIL');S=ROOT/'independent_runs/unified_vs_separate_20260919';C=ROOT/'independent_runs/coordination_20260919'
CODE=ROOT/'code/unified-vs-separate-20260919';PY=str(ROOT/'environment/venv/bin/python');ENTRY=CODE/'scripts/uvs'

def main():
    suite=json.loads((S/'suite.json').read_text());existing=[json.loads(p.read_text()) for p in (C/'jobs').glob('*.json')]
    batches=[{'id':'mas','dependency_id':'closed_mas_mechanism_20260919','job_prefixes':['mas_'],
      'closure_file':str(ROOT/'independent_runs/mas_mechanism_20260919/batch_closure.json')},
      {'id':'baselines','dependency_id':'closed_new_baselines_20260919','job_prefixes':['additional_'],
      'closure_file':str(ROOT/'independent_runs/new_baselines_20260919/batch_closure.json')}]
    requirements={'scheduler_state':str(C/'state.json'),'jobs_dir':str(C/'jobs'),'batches':batches}
    _write_json(S/'queue/dependencies.json',requirements)
    closed=[b['dependency_id'] for b in batches]
    base={'cwd':str(CODE),'env':{'PYTHONPATH':str(CODE/'src'),'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[0,1],
      'batch':'unified_vs_separate','code_release':str(S/'code_release.json')}
    for b in batches:
        j={**base,'id':b['dependency_id'],'batch':'predecessor_closeout_validation','command':[PY,'-B',str(ENTRY/'closure_check.py'),'--batch',b['id']],
            'dependencies':[j['id'] for j in existing if any(j['id'].startswith(p) for p in b['job_prefixes'])],
            'completion_file':str(S/'evidence'/f'{b["id"]}_closeout_accepted.json'),'priority':1800,'full_sequence':False}
        _write_json(S/'queue/owner_closeout_templates'/f'{b["id"]}.json',j)
    jobs=[{**base,'id':'uvs_gpu_preflight_20260919_r1','command':[PY,'-B',str(ENTRY/'checks.py'),'gpu'],
        'dependencies':closed,'completion_file':str(S/'evidence/gpu_preflight.json'),'completion_status':'PASS','priority':2000,'full_sequence':False}]
    for cfg in suite['jobs']:
        deps=closed+['uvs_gpu_preflight_20260919_r1']
        if cfg['protocol']=='three':deps += [j['id'] for j in suite['jobs'] if j['protocol']=='four']
        jobs.append({**base,'id':cfg['id'],'command':[PY,'-u','-B',str(ENTRY/'separate.py'),'--config',cfg['config']],
            'dependencies':deps,'completion_file':str(Path(cfg['run_root'])/'status.json'),'priority':2010 if cfg['protocol']=='four' else 2020,
            'full_sequence':True,'config_sha256':sha(cfg['config'])})
    jobs.append({**base,'id':'uvs_collect_20260919_r1','command':[PY,'-B',str(ENTRY/'report.py'),'--require-complete'],
        'dependencies':closed+[j['id'] for j in suite['jobs']],'completion_file':str(S/'results/completion.json'),'priority':2030,'full_sequence':False})
    jobs.append({**base,'id':'uvs_profile_20260919_r1','allowed_gpus':[0],'command':[PY,'-B',str(ENTRY/'profile.py')],
        'dependencies':closed+['uvs_collect_20260919_r1'],'completion_file':str(S/'results/profile_completion.json'),'priority':2040,'full_sequence':False})
    jobs.append({**base,'id':'uvs_final_report_20260919_r1','command':[PY,'-B',str(ENTRY/'report.py'),'--require-complete'],
        'dependencies':closed+['uvs_profile_20260919_r1'],'completion_file':str(S/'results/completion.json'),'priority':2050,'full_sequence':False})
    for j in jobs:_write_json(S/'queue/jobs'/f'{j["id"]}.json',j)
    _write_json(S/'queue_manifest.json',{'jobs':jobs,'status':'WAITING_FOR_PREDECESSORS','training_jobs':8,'closure_templates_submitted':False})
    if '--submit' in sys.argv:
        receipts=[]
        for j in jobs:
            receipts.append(subprocess.check_output([PY,str(C/'submit.py'),str(S/'queue/jobs'/f'{j["id"]}.json')],text=True).strip())
        _write_json(S/'queue_registration.json',{'status':'WAITING_FOR_PREDECESSORS','receipts':receipts,'training_jobs':8,'closure_dependencies':closed,'new_scheduler_started':False})
        _write_json(C/'unified_vs_separate_preparation.json',{'status':'WAITING_FOR_PREDECESSORS','suite':str(S),'registration':str(S/'queue_registration.json'),
            'closure_contract':str(S/'queue/README.md'),'training_jobs':8,'new_gpu_jobs_started':0,'missing_closure_dependencies':closed})
if __name__=='__main__':main()
