#!/usr/bin/env python3
"""Immutable sequence entrypoint and batch barrier for the one shared scheduler."""
import argparse,hashlib,json,math,os,subprocess,sys,time
from pathlib import Path
from remcil.training.runner import RunPlan
from remcil.cli.registry import build_method
from remcil.training.provenance import git_state

def read(p):return json.loads(Path(p).read_text())
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
    return h.hexdigest()
def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.partial')
    tmp.write_text(json.dumps(d,indent=2)+'\n');os.replace(tmp,p)

def validate_run(plan_path,require_complete=True):
    plan=RunPlan.from_json(plan_path);root=Path(plan.config.output_dir)/plan.config.run_id
    assert read(root/'status.json')['status']=='COMPLETED'
    manifest=read(root/'run_manifest.json')
    assert manifest['protocol_sha256']==plan.spec.protocol_sha256
    rows=[]
    for stage in plan.spec.stage_names:
        report=read(root/'reports'/f'stage_{stage}.json')
        assert report['epochs']==10 and report['optimizer_steps']==report['steps_per_epoch']*10
        assert math.isfinite(report['evaluation']['cumulative_mauprc'])
        assert (root/'checkpoints'/f'canonical_{stage}.pt').is_file()
        assert (root/'checkpoints'/f'complete_{stage}.pt').is_file()
        pred=root/'predictions'/f'test_{stage}.parquet'
        assert pred.is_file()
        rows.append({'stage':stage,'model_sha256':report['canonical_model_state_sha256'],
                     'prediction_sha256':sha(pred),'steps':report['optimizer_steps']})
    return {'run_id':plan.config.run_id,'protocol_sha256':plan.spec.protocol_sha256,'stages':rows,'status':'COMPLETED'}

def main(a):
    suite=Path(a.suite);manifest=read(suite/'suite.json')
    if a.action=='admit':
        code=git_state()
        assert not code['dirty'] and code['commit']==manifest['code_commit']
        cpu=read(suite/'audit'/'cpu_gate.json');assert cpu['status']=='PASS'
        evidence={}
        for name in manifest['methods']:
            p=suite/'preflight'/f'{name}_gpu_preflight.json';report=read(p)
            assert report['status']=='PASS' and report['code']['commit']==code['commit'] and not report['code']['dirty']
            assert report['initial_model_sha256']==manifest['initialization']['model_state_sha256']
            evidence[str(p)]=sha(p)
        for job in manifest['jobs']:
            candidate=read(job['freeze_candidate'])
            assert sha(job['freeze_candidate'])==job['freeze_candidate_sha256']
            assert candidate['readiness']=='PENDING_GPU_QUALIFICATION'
            for path,digest in candidate['artifact_hashes'].items():assert sha(path)==digest, path
            assert candidate['git_commit']==code['commit']
            candidate.update(readiness='GO',gpu_qualification_sha256=evidence,admitted_at=time.time())
            destination=Path(job['freeze'])
            if destination.exists():
                previous=read(destination)
                assert previous['artifact_hashes']==candidate['artifact_hashes']
                assert previous['gpu_qualification_sha256']==evidence
            else:write(destination,candidate)
        write(suite/'admission.json',{'status':'COMPLETED','code_commit':code['commit'],
            'qualified_methods':manifest['methods'],'formal_sequences':12,'time':time.time()})
        return
    if a.action=='barrier':
        jobs=[j for j in manifest['jobs'] if j['protocol']=='four']
        assert len(jobs)==6
        results=[validate_run(j['plan']) for j in jobs]
        write(suite/'batch_A_gate.json',{'status':'COMPLETED','four_stage_sequences':results,
            'common_failure_checks':['complete stage/update budgets','finite evaluator aggregates','prediction artifacts','protocol identity'],
            'time':time.time()});return
    if a.action=='finalize':
        subprocess.run([sys.executable,str(Path(__file__).with_name('additional_report.py')),'--suite',str(suite)],check=True)
        return
    job=next(j for j in manifest['jobs'] if j['id']==a.job)
    frozen=read(job['freeze'])
    for p,h in frozen['artifact_hashes'].items():assert sha(p)==h,('frozen artifact changed',p)
    for p,h in frozen['gpu_qualification_sha256'].items():assert sha(p)==h,('qualification evidence changed',p)
    code=git_state();assert not code['dirty'] and code['commit']==frozen['git_commit']
    for name in manifest['methods']:
        evidence=read(suite/'preflight'/f'{name}_gpu_preflight.json')
        assert evidence['status']=='PASS' and evidence['code']['commit']==frozen['git_commit']
    assert read(suite/'audit'/'cpu_gate.json')['status']=='PASS'
    assert read(suite/'admission.json')['status']=='COMPLETED'
    if job['protocol']=='three':assert read(suite/'batch_A_gate.json')['status']=='COMPLETED'
    cmd=[sys.executable,'-u','-B','-m','remcil.cli.run','--plan',job['plan'],'--method',job['method_config']]
    write(suite/'commands'/f'{a.job}.json',{'command':cmd,'cwd':os.getcwd(),'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'time':time.time()})
    subprocess.run(cmd,check=True)
    result=validate_run(job['plan']);write(suite/'completions'/f'{a.job}.json',result)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['admit','run','barrier','finalize']);p.add_argument('--suite',required=True);p.add_argument('--job');main(p.parse_args())
