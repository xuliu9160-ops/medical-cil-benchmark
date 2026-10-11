#!/usr/bin/env python3
"""Prepare immutable plans and queue descriptors; never starts a scheduler or GPU."""
import argparse,datetime,hashlib,json,os,re,shutil,subprocess,sys
from pathlib import Path
import torch
from remcil.training.runner import RunPlan
from remcil.training.provenance import git_state,environment
from remcil.training.checkpoint import model_state_sha256
from remcil.models.factory import build_initial_model
from remcil.methods.additional_common import DEFAULTS
from remcil.cli.registry import build_method

def read(p):return json.loads(Path(p).read_text())
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(d,indent=2)+'\n')
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()

def main(a):
    suite=a.suite.resolve();root=suite.parents[1];snapshot=a.snapshot.resolve()
    code=git_state();assert code['repository']==str(snapshot) and not code['dirty']
    assert not (suite/'suite.json').exists(),'prepare is single-use; do not overwrite an existing frozen suite'
    torch.set_num_threads(1)
    methods=list(DEFAULTS);jobs=[];comparisons=[];queue=[]
    logfile=suite/'audit'/'cpu_gate_final_r2.log'
    log=logfile.read_text();assert re.search(r'141 passed',log) and 'failed' not in log
    cpu={'status':'PASS','tests':141,'subtests':7,'log':str(logfile),'log_sha256':sha(logfile),
         'code_commit':code['commit'],'gpu_tests':'PENDING_SHARED_QUEUE',
         'command':'pytest -q tests/methods/test_additional_baselines.py tests/core/test_training_engine.py tests/core/test_runner.py tests/core/test_model.py tests/core/test_head.py tests/core/test_labels.py'}
    write(suite/'audit'/'cpu_gate.json',cpu)
    write(suite/'environment.json',environment())
    from importlib.metadata import distributions
    packages=json.dumps(sorted([{'name':d.metadata['Name'],'version':d.version} for d in distributions()],key=lambda row:row['name'].lower()),indent=2)+'\n'
    (suite/'environment_packages.json').write_text(packages)
    common_artifacts={str(suite/'audit'/'cpu_gate.json'):sha(suite/'audit'/'cpu_gate.json')}
    for name in methods:
        config=suite/'configs'/f'{name}.json'
        write(config,dict(schema_version=1,method=name,method_hyperparameters=DEFAULTS[name]))
        build_method(config)
        dest=suite/'methods'/name/'paper_to_code.md';dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(snapshot/'docs/new_baselines'/name/'paper_to_code.md',dest)
        common_artifacts[str(config)]=sha(config);common_artifacts[str(dest)]=sha(dest)
    shutil.copyfile(snapshot/'docs/new_baselines/COMPATIBILITY.md',suite/'COMPATIBILITY.md')
    common_artifacts[str(suite/'COMPATIBILITY.md')]=sha(suite/'COMPATIBILITY.md')
    common_artifacts[str(suite/'references/sources.json')]=sha(suite/'references/sources.json')
    initial=None
    for protocol,release,prefix in [('four','release_v0.2.0_4stage_seed2027_r1','formal_v020_4stage_s2027_20260912_r1_'),('three','release_v0.1.1_seed2027_r3','formal_v011_s2027_20260909_r3_')]:
        template=root/'experiments/formal'/release/'plan.json';base=read(template)
        parsed=RunPlan.from_json(template)
        provider=parsed.build_provider();provider.assert_formal_ready()
        release_root=Path(base['protocol']).parent
        paths=[p for p in release_root.rglob('*') if p.is_file() and p.suffix in ('.json','.csv','.yaml','.yml','.parquet')]
        data_hashes={str(p):sha(p) for p in sorted(paths)}
        data_hashes[str(template)]=sha(template)
        write(suite/'data'/f'{protocol}_hashes.json',data_hashes)
        if initial is None:
            model=build_initial_model(parsed.config.model_config,parsed.spec.cumulative_head_size('T0'),2027,2027)
            path=suite/'initialization'/'shared_scratch_seed2027.pt';path.parent.mkdir(exist_ok=True)
            torch.save(model.state_dict(),path)
            initial={'initialization':'scratch','pretrained_source':None,'seed':2027,'path':str(path),
                     'model_state_sha256':model_state_sha256(model.state_dict()),'file_sha256':sha(path),
                     'parameters':sum(p.numel() for p in model.parameters()),'T0_policy':'all six independently train full T0'}
            write(suite/'initialization/initialization.json',initial);del model
        for name in methods:
            job_id=f'additional_{protocol}_{name}_20260919_r1'
            plan_path=suite/'plans'/f'{job_id}.json';freeze=suite/'freezes'/f'{job_id}.json';candidate=suite/'freeze_candidates'/f'{job_id}.json'
            cfg=suite/'configs'/f'{name}.json';plan=read(template)
            plan['run'].update(run_id=job_id,output_dir=str(suite/'runs'),release_freeze=str(freeze),device='cuda:0')
            write(plan_path,plan);resolved=RunPlan.from_json(plan_path)
            method,_=build_method(cfg)
            artifact_hashes={**common_artifacts,**data_hashes,str(plan_path):sha(plan_path),
                str(suite/'initialization/initialization.json'):sha(suite/'initialization/initialization.json')}
            frozen={'readiness':'PENDING_GPU_QUALIFICATION','git_commit':code['commit'],'base_commit':a.base_commit,
                'protocol_sha256':resolved.spec.protocol_sha256,'common_config_sha256':resolved.config.config_sha256,
                'method_hyperparameters':{name:method.describe()['hyperparameters']},'data_config':resolved.data,
                'budget_approval':{'source':'explicit user request 2026-09-19; six four-stage then six original-three-stage; stop monitoring after queue registration',
                    'epochs_per_stage':10,'seed':2027,'checkpoint':'last_epoch'},
                'artifact_hashes':artifact_hashes,'initialization':initial,
                'execution':{'allowed_cuda_visible_devices':['0','1'],'amp':False,'ddp':False},
                'qualification_policy':'GO created by shared-scheduler admission only after all six native GPU preflights PASS'}
            write(candidate,frozen)
            jobs.append({'id':job_id,'method':name,'protocol':protocol,'new':True,'plan':str(plan_path),'method_config':str(cfg),
                'freeze':str(freeze),'freeze_candidate':str(candidate),'freeze_candidate_sha256':sha(candidate),
                'run_root':str(suite/'runs'/job_id)})
        for name in ('vanilla','er','lwf','ewc','mas','derpp'):
            path=root/'experiments/formal'/f'{prefix}{name}'
            assert (path/'run_manifest.json').exists()
            comparisons.append({'id':f'{protocol}_historical_{name}','protocol':protocol,'method':name,'run_root':str(path),'new':False})
    spec={'methods':methods,'jobs':jobs,'comparison_jobs':comparisons,'code_commit':code['commit'],
          'base_commit':a.base_commit,'code_snapshot':str(snapshot),'initialization':initial,
          'seed':2027,'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'no_human_background_monitoring':True,'failure_policy':'explicit FAILED/BLOCKED; no automatic restart'}
    write(suite/'suite.json',spec)
    common={'cwd':str(snapshot),'env':{'PYTHONPATH':str(snapshot/'src')+':'+str(snapshot/'scripts'),'PYTHONDONTWRITEBYTECODE':'1'},'allowed_gpus':[0,1]}
    def q(ident,batch,argv,completion,deps=(),priority=1000,status='COMPLETED',full=False):
        item={**common,'id':ident,'batch':batch,'command':[sys.executable,'-u','-B',*map(str,argv)],
              'completion_file':str(completion),'completion_status':status,'dependencies':list(deps),'priority':priority,'full_sequence':full}
        queue.append(item);write(suite/'queue'/f'{ident}.json',item)
    preflights=[]
    for i,name in enumerate(methods):
        ident=f'additional_preflight_{name}_20260919_r1';preflights.append(ident)
        plan=next(j['plan'] for j in jobs if j['method']==name and j['protocol']=='four')
        q(ident,'baseline_qualification',[snapshot/'scripts/additional_preflight.py','--method',name,'--plan',plan,'--output',suite/'preflight'],
          suite/'preflight'/f'{name}_gpu_preflight.json',priority=1000+i,status='PASS')
    admission='additional_admission_20260919_r1';barrier='additional_batch_A_gate_20260919_r1';final='additional_figures_20260919_r1'
    def action(name,job=None):
        return [snapshot/'scripts/additional_sequence.py',name,'--suite',suite]+(['--job',job] if job else [])
    q(admission,'baseline_admission',action('admit'),suite/'admission.json',preflights,priority=1100)
    four=[j['id'] for j in jobs if j['protocol']=='four']
    for i,job in enumerate(jobs):
        deps=[admission] if job['protocol']=='four' else [admission,barrier,*four]
        q(job['id'],'baseline_'+job['protocol'],action('run',job['id']),suite/'completions'/f'{job["id"]}.json',deps,priority=1200+i,full=True)
    q(barrier,'baseline_batch_barrier',action('barrier'),suite/'batch_A_gate.json',four,priority=1300)
    q(final,'baseline_reports',action('finalize'),suite/'results/completion.json',[j['id'] for j in jobs],priority=1500)
    write(suite/'queue_manifest.json',{'jobs':[j['id'] for j in queue],'formal_sequences':12,'four':6,'three':6,
          'qualification_jobs':6,'admission':admission,'barrier':barrier,'reports':final,'shared_scheduler':str(root/'independent_runs/coordination_20260919/scheduler.py')})
    print(json.dumps({'status':'PREPARED','queue_jobs':len(queue),'formal_sequences':12,'code_commit':code['commit']}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--base-commit',default='286b1f9');main(p.parse_args())
