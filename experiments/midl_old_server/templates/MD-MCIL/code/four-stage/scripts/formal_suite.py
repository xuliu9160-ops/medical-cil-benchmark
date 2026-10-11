#!/usr/bin/env python3
"""Persistent formal matrix: wait, qualify, freeze, Vanilla closeout, then baselines."""
from __future__ import annotations
import argparse, csv, dataclasses, fcntl, gc, json, os, subprocess, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from remcil.cli.registry import build_method
from remcil.training.runner import RunPlan
from remcil.training.checkpoint import load_checkpoint
from remcil.training.provenance import append_event, check_identity, environment, git_state, run_identity
from remcil.visualization.io import atomic_json, digest, utc
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc
from remcil.evaluation.artifacts import anonymous_id


def process_alive(pid):
    try:
        text=(Path('/proc')/str(pid)/'stat').read_text()
        return text.rsplit(')',1)[1].split()[0]!='Z'
    except FileNotFoundError:return False


def gpu_information(index):
    text=subprocess.check_output(['nvidia-smi',f'--id={index}','--query-gpu=uuid,name,memory.total','--format=csv,noheader,nounits'],text=True)
    uuid,name,memory=[part.strip() for part in text.strip().split(',')]
    return {'index':index,'uuid':uuid,'name':name,'memory_mib':int(memory)}


def active_gpu_pids(uuid):
    text=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    return [int(row.split(',')[1]) for row in text.splitlines() if row.split(',')[0].strip()==uuid and int(row.split(',')[1])!=os.getpid()]


def wait_for_gpu(suite, update):
    gpu=gpu_information(suite['gpu']);last=None
    while True:
        parents=[pid for pid in suite['wait_pids'] if process_alive(pid)]
        processes=active_gpu_pids(gpu['uuid'])
        if not parents and not processes:break
        state=(tuple(parents),tuple(processes))
        if state!=last:update('WAITING_GPU',waiting_for_pilot_pids=parents,gpu_processes=processes,gpu=gpu);last=state
        time.sleep(15)
    return gpu


def closeout(plan, job, output):
    root=Path(job['run_root']);manifest=json.loads((root/'run_manifest.json').read_text());identity=json.loads((root/'provenance.json').read_text())
    assert json.loads((root/'status.json').read_text())['status']=='COMPLETED'
    assert manifest['run_tier']=='formal' and manifest['eligible_for_main_table']
    assert len(manifest['stages'])==len(plan.spec.stage_names)
    expected=run_identity(plan.spec,dataclasses.replace(plan.config,run_id=job['run_id']),build_method(job['method_config'])[0],plan.data)
    check_identity(identity,expected)
    reference={};results=[];expected_cohorts={}
    for split in ["test","dev"]:
        for source,name,key in [("native_2d","mimic_silver_test" if split=="test" else "mimic_t0_dev","study_id"),("native_3d","ctrate_test" if split=="test" else "ctrate_t0_dev","scan_id")]:
            frame=pd.read_parquet(Path(plan.data["manifest_dir"])/(name+".parquet"));frame=frame[frame.exclusion_reason.eq("")].copy()
            frame["sample_key"]=[anonymous_id(source,v) for v in frame[key]];frame=frame.sort_values("sample_key")
            expected_cohorts[split,source]=frame
    for stage in plan.spec.stage_names:
        canonical=load_checkpoint(root/'checkpoints'/f'canonical_{stage}.pt',plan.spec,expected_kind='canonical',expected_stage=stage)
        check_identity(canonical.run_provenance,identity)
        model_hash=canonical.model_state_sha256;del canonical;gc.collect()
        resume=load_checkpoint(root/'checkpoints'/f'resume_{stage}.pt',plan.spec,expected_kind='resume',expected_stage=stage)
        check_identity(resume.run_provenance,identity)
        assert resume.epoch==plan.config.epochs_per_stage and resume.global_step==resume.scheduler_state['total_steps'] and resume.optimizer_state_dict is not None and resume.scheduler_state is not None and resume.rng_state is not None
        assert resume.model_state_sha256==model_hash
        del resume;gc.collect()
        for split in ['test','dev']:
            frame=pd.read_parquet(root/'predictions'/f'{split}_{stage}.parquet')
            assert not frame.sample_id.duplicated().any()
            assert set(frame.source)=={'native_2d','native_3d'}
            assert frame.checkpoint_stage.eq(stage).all() and frame.split.eq(split).all()
            assert frame.patient_id.str.len().eq(64).all()
            expected_ids=list(plan.spec.seen_class_indices(stage));assert all(list(ids)==expected_ids for ids in frame.class_ids)
            metrics=json.loads((root/'metrics'/f'{split}_{stage}_per_class.json').read_text())
            for source,part in frame.groupby('source'):
                part=part.sort_values('sample_id');ids=part.sample_id.tolist();pids=part.patient_id.tolist()
                scores=torch.tensor(np.stack(part.logits),dtype=torch.float32);targets=torch.tensor(np.stack(part.targets));mask=torch.tensor(np.stack(part.valid_masks),dtype=torch.bool)
                assert torch.isfinite(scores).all()
                assert np.allclose(np.stack(part.probabilities),scores.sigmoid().numpy(),atol=1e-7,rtol=1e-7)
                key=(split,source);expected_frame=expected_cohorts[key]
                assert ids==expected_frame.sample_key.tolist()
                expected_y=np.array([list(v) for v in expected_frame.global_target_vector])=='1'
                expected_m=np.array([list(v) for v in expected_frame.source_valid_label_mask])=='1'
                assert np.array_equal(targets.numpy(),expected_y[:,:len(expected_ids)])
                assert np.array_equal(mask.numpy(),expected_m[:,:len(expected_ids)])
                assert pids==[anonymous_id(source,v) for v in expected_frame.patient_id]
                if key in reference:
                    old=reference[key];assert ids==old[0] and pids==old[1]
                    width=old[2].shape[1];assert torch.equal(targets[:,:width],old[2]) and torch.equal(mask[:,:width],old[3])
                reference[key]=(ids,pids,targets,mask)
                aps=compute_per_class_ap(scores,targets,mask);aucs=compute_per_class_auroc(scores,targets,mask)
                for ap,auc in zip(aps,aucs,strict=True):
                    saved=next(m for m in metrics if m['source']==source and m['class_id']==ap.class_index)
                    for field,actual in [('AP',ap.average_precision if ap.defined else None),('AUROC',auc.auroc if auc.defined else None)]:
                        if actual is None:assert saved[field] is None
                        else:assert abs(saved[field]-actual)<1e-12
        metric=json.loads((root/'metrics'/f'test_{stage}_summary.json').read_text())
        results.append({'method':job['method'],'stage':stage,'seed':2027,'run_id':job['run_id'],**metric})
    result={'status':'PASS','run_id':job['run_id'],'checkpoint_resume_identity':True,'fixed_cohorts':True,'per_class_metrics_recomputed':True,'results':results}
    if output.exists():raise FileExistsError('closeout already exists')
    atomic_json(output,result);return result


def qualify_derpp(qualification_plan, output):
    plan=RunPlan.from_json(qualification_plan);run_root=Path(plan.config.output_dir)
    a=load_checkpoint(run_root/plan.config.run_id/'checkpoints/canonical_T0.pt',plan.spec)
    b=load_checkpoint(run_root/(plan.config.run_id+'_derpp')/'checkpoints/canonical_T0.pt',plan.spec)
    exact=a.model_state_sha256==b.model_state_sha256
    left=a.model.state_dict();right=b.model.state_dict()
    maximum=max(float((left[k]-right[k]).abs().max()) for k in left)
    assert all(torch.allclose(left[k],right[k],rtol=1e-5,atol=1e-6) for k in left)
    manifest=json.loads((run_root/(plan.config.run_id+'_derpp')/'run_manifest.json').read_text())
    assert len(manifest['stages'])==3
    result={'status':'PASS','method':'derpp','same_gpu_T0_state_exact':exact,'maximum_parameter_abs_error':maximum,'stages_completed':3,'run_root':str(run_root/(plan.config.run_id+'_derpp'))}
    atomic_json(output,result);del a,b,left,right;gc.collect();return result


def capture_packages(python, destination):
    """Read installed metadata without installing pip or changing the environment."""
    code = 'import importlib.metadata as m,json; print(json.dumps(sorted([{"name":d.metadata["Name"],"version":d.version,"direct_url":d.read_text("direct_url.json")} for d in m.distributions()],key=lambda d:d["name"].lower()),indent=2))'
    with destination.open('x') as handle:
        subprocess.run([python,'-B','-c',code],stdout=handle,check=True)


def assert_inheritable_paths(changed):
    allowed={'scripts/formal_suite.py','scripts/prepare_formal.py'}
    blocked=[name for name in changed if name not in allowed and not name.endswith('.md') and not name.startswith('tests/')]
    if blocked:raise ValueError('qualification invalidated by changed execution inputs: '+', '.join(blocked))


def comparable_config(plan):
    value=plan.config.to_dict()
    for name in ['run_id','release_freeze']:value.pop(name,None)
    return value


def inherit_qualification(suite, assets, current_git):
    previous_path=Path(suite['reuse_qualification_from']);previous=json.loads(previous_path.read_text())
    result=json.loads(Path(previous['qualification_result']).read_text())
    previous_git=result['git']
    assert result['status']=='PASS' and not previous_git['dirty'] and not current_git['dirty']
    assert previous_git['repository']==current_git['repository']
    changed=subprocess.check_output(['git','-C',str(ROOT),'diff','--name-only',previous_git['commit'],current_git['commit']],text=True).splitlines()
    assert_inheritable_paths(changed)
    for key in ['plan','qualification_plan']:
        old,new=RunPlan.from_json(previous[key]),RunPlan.from_json(suite[key])
        assert comparable_config(old)==comparable_config(new)
        assert old.spec.protocol_sha256==new.spec.protocol_sha256
        old_data,new_data=dict(old.data),dict(new.data)
        if key=='qualification_plan':
            old_data.pop('manifest_dir');new_data.pop('manifest_dir')
        assert old_data==new_data
    assert suite['gpu']==previous['gpu'] and digest(suite['data_gate'])==digest(previous['data_gate'])
    assert {j['method']:json.loads(Path(j['method_config']).read_text()) for j in suite['jobs']}=={j['method']:json.loads(Path(j['method_config']).read_text()) for j in previous['jobs']}
    derpp_path=previous_path.parent/'derpp_qualification.json';derpp=json.loads(derpp_path.read_text())
    assert derpp['status']=='PASS' and derpp['stages_completed']==3
    provenance=json.loads((Path(derpp['run_root'])/'provenance.json').read_text())
    assert provenance['git']==previous_git and provenance['method']=='derpp'
    assert git_state()==current_git
    destination=Path(suite['qualification_result']);destination.parent.mkdir(parents=True,exist_ok=True)
    with destination.open('xb') as handle:handle.write(Path(previous['qualification_result']).read_bytes())
    with (assets/'derpp_qualification.json').open('xb') as handle:handle.write(derpp_path.read_bytes())
    record={'status':'PASS','qualified_git':previous_git,'current_git':current_git,'changed_paths':changed,
            'unchanged':'src, configs, preprocessing and scientific qualification scripts; formal and diagnostic config/protocol/data; method parameters; GPU',
            'source_qualification':previous['qualification_result'],'source_derpp_qualification':str(derpp_path),
            'reason':'Launcher/environment inventory correction only; no repeated GPU smoke for unchanged pipeline.'}
    atomic_json(assets/'qualification_inheritance.json',record)
    append_event(suite['registry'],{'event_type':'qualification_inherited',**record})
    return record


def freeze_release(suite, plan, git, gpu, assets):
    qualification=json.loads(Path(suite['qualification_result']).read_text());data_gate=json.loads(Path(suite['data_gate']).read_text())
    assert qualification['status']=='PASS' and data_gate['status']=='PASS'
    inheritance_path=assets/'qualification_inheritance.json'
    if qualification['git']!=git:
        inherited=json.loads(inheritance_path.read_text())
        assert inherited['status']=='PASS' and inherited['qualified_git']==qualification['git'] and inherited['current_git']==git
    assert data_gate['protocol_sha256']==plan.spec.protocol_sha256
    assert git_state()==git and not git['dirty']
    hashes={}
    packages=assets/'environment_packages.json'
    capture_packages(suite['python'],packages)
    paths=[Path(suite['plan']),Path(plan.protocol_path),Path(suite['case_manifest']),Path(suite['visualization_config']),Path(suite['data_config']),
           ROOT/'configs/runs/formal_budget_proposal.json',Path(suite['release'])/'label_mapping.yaml',
           assets/'suite.json',Path(suite['qualification_plan']),packages,Path(suite['release'])/'release_report.json']
    paths += [Path(job['method_config']) for job in suite['jobs']]
    paths += list((ROOT/'preprocessing').glob('*.yaml'))
    for path in paths:hashes[str(path)]=digest(path)
    methods={job['method']:build_method(job['method_config'])[0].describe()['hyperparameters'] for job in suite['jobs']}
    frozen={'readiness':'GO','utc':utc(),'git_commit':git['commit'],'tag':suite['tag'],'benchmark_release':'benchmark_v0.1.1',
            'protocol_sha256':plan.spec.protocol_sha256,'common_config_sha256':plan.config.config_sha256,
            'method_hyperparameters':methods,'data_config':plan.data,'budget_approval':suite['budget_approval'],
            'seed_set':[2027],'gpu':gpu,'execution':{'cuda_visible_devices':str(suite['gpu']),'amp':False,'ddp':False,'deterministic_algorithms':True,'cudnn_deterministic':True,'cudnn_benchmark':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8'},
            'environment':qualification['environment'],'pretrained_weights':None,'initialization':'scratch','checkpoint_selection':'last_epoch',
            'files_sha256':hashes,'manifest_sha256':dict(plan.spec.data_binding.manifest_sha256),
            'qualification':suite['qualification_result'],'qualification_sha256':digest(suite['qualification_result']),
            'qualification_source_git':qualification['git'],
            'qualification_inheritance':str(inheritance_path) if inheritance_path.exists() else None,
            'qualification_inheritance_sha256':digest(inheritance_path) if inheritance_path.exists() else None,
            'data_gate':suite['data_gate'],'data_gate_sha256':digest(suite['data_gate']),
            'derpp_qualification':str(assets/'derpp_qualification.json'),'derpp_qualification_sha256':digest(assets/'derpp_qualification.json'),
            'visualization_rule':'fixed existing dev cases, 64-point power-Gauss IG; failed sanity withholds heatmaps; scale derived once from formal Vanilla T0'}
    destination=Path(suite['freeze'])
    if destination.exists():raise FileExistsError('formal freeze already exists')
    subprocess.run(['git','-C',str(ROOT),'-c','user.name=Codex','-c','user.email=codex@localhost','tag','-a',suite['tag'],git['commit'],'-m','MD-MCIL formal release: approved budget, data gate and real GPU qualification passed'],check=True)
    atomic_json(destination,frozen)
    append_event(suite['registry'],{'event_type':'release_freeze','status':'GO','freeze':str(destination),'git_commit':git['commit'],'gpu':gpu})
    return frozen


def execute_jobs(jobs, train, verify, visualize, complete):
    """Sequential dependency gate, shared by real execution and ordering tests."""
    for job in jobs:
        train(job)
        evidence=verify(job)
        visualize(job)
        complete(job,evidence)


def main(config_path):
    suite=json.loads(config_path.read_text());assets=config_path.parent;logs=assets/'logs';logs.mkdir(exist_ok=True)
    lock=(assets/'suite.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    identity_path=assets/'suite_identity.json'
    if identity_path.exists():raise FileExistsError('suite already dispatched; inspect its state before any restart')
    git=git_state();assert not git['dirty'];initial_config_hash=digest(config_path)
    atomic_json(identity_path,{'git':git,'suite_sha256':initial_config_hash,'pid':os.getpid(),'utc':utc(),'command':sys.argv})
    status={'suite_id':suite['suite_id'],'jobs':{},'pid':os.getpid()}
    def update(phase,**details):
        status.update(phase=phase,utc=utc(),**details);atomic_json(assets/'suite_status.json',status)
        print(json.dumps({'phase':phase,**details,'utc':status['utc']}),flush=True)
        lines=['# Formal experiment execution\n',f"Updated: {status['utc']}\n",f"Phase: **{phase}**; code `{git['commit']}`; data `benchmark_v0.1.1`.\n"]
        lines += [f"- {name}: {value}\n" for name,value in status['jobs'].items()]
        (assets/'CURRENT_STATUS.md').write_text('\n'.join(lines))
    env={**os.environ,'CUDA_VISIBLE_DEVICES':str(suite['gpu']),'CUBLAS_WORKSPACE_CONFIG':':4096:8','OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(ROOT/'src'),'MPLCONFIGDIR':'/tmp/mdmcil-formal-mpl'}
    def command(arguments, name):
        path=logs/(name+'.log')
        with path.open('x') as handle:
            child=subprocess.Popen([suite['python'],'-B','-u',*arguments],cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT)
            update(status['phase'],child_pid=child.pid,log=str(path))
            rc=child.wait()
        if rc:raise RuntimeError(f'{name} exited {rc}; see {path}')
    try:
        update('WAITING_GPU')
        gpu=wait_for_gpu(suite,update)
        assert git_state()==git and digest(config_path)==initial_config_hash
        update('QUALIFYING',gpu=gpu)
        if suite.get('reuse_qualification_from'):
            inherit_qualification(suite,assets,git)
        else:
            command(['scripts/qualify_release.py','--plan',suite['qualification_plan'],'--output',suite['qualification_result']],'qualification')
            qplan=RunPlan.from_json(suite['qualification_plan']);derpp=next(j for j in suite['jobs'] if j['method']=='derpp')
            command(['-m','remcil.cli.run','--plan',suite['qualification_plan'],'--method',derpp['method_config'],'--run-id',qplan.config.run_id+'_derpp'],'derpp_qualification')
            qualify_derpp(suite['qualification_plan'],assets/'derpp_qualification.json')
        plan=RunPlan.from_json(suite['plan']);freeze_release(suite,plan,git,gpu,assets)
        update('GO',freeze=suite['freeze'])
        tables=[]
        def train(job):
            assert git_state()==git
            status['jobs'][job['method']]='TRAINING';update('TRAINING',method=job['method'],run_id=job['run_id'])
            command(['-m','remcil.cli.run','--plan',suite['plan'],'--method',job['method_config'],'--run-id',job['run_id']],job['method']+'_training')
        def verify(job):
            update('VERIFYING',method=job['method'])
            result=closeout(plan,job,assets/(job['method']+'_closeout.json'))
            append_event(suite['registry'],{'event_type':'closeout_verified','run_id':job['run_id'],'status':'PASS','closeout':str(assets/(job['method']+'_closeout.json'))})
            return result
        def visualize(job):
            update('VISUALIZING',method=job['method'])
            out=Path(suite['visualization_root'])/job['run_id']
            command(['scripts/codex_visualize.py','--run-tier','formal','--run-id',job['run_id'],'--method',job['method'],
                     '--protocol-manifest',plan.protocol_path,'--checkpoint-stage-mapping',job['mapping'],'--prediction-directory',str(Path(job['run_root'])/'predictions'),
                     '--case-manifest',suite['case_manifest'],'--attribution-config',suite['visualization_config'],'--output-directory',str(out),'--data-config',suite['data_config'],'--registry',suite['registry']],job['method']+'_visualization')
            assert json.loads((out/'status.json').read_text())['status']=='COMPLETE'
        def complete(job,evidence):
            tables.extend(evidence['results']);status['jobs'][job['method']]='COMPLETED'
            atomic_json(assets/('table_after_'+job['method']+'.json'),tables)
            path=assets/('table_after_'+job['method']+'.csv')
            with path.open('x',newline='') as handle:
                fields=['method','stage','seed','run_id','cumulative_mauprc','old_mauprc','new_mauprc','shared_mauprc','average_forgetting']
                writer=csv.DictWriter(handle,fieldnames=fields,extrasaction='ignore');writer.writeheader();writer.writerows(tables)
            append_event(suite['registry'],{'event_type':'formal_method_complete','run_id':job['run_id'],'method':job['method'],'status':'COMPLETED','table':str(path),'visualization':str(Path(suite['visualization_root'])/job['run_id'])})
            update('METHOD_COMPLETE',method=job['method'],latest_table=str(path))
        execute_jobs(suite['jobs'],train,verify,visualize,complete)
        update('COMPLETED',child_pid=None)
    except Exception as error:
        update('BLOCKED',error=str(error),child_pid=None)
        append_event(suite['registry'],{'event_type':'formal_suite_blocked','status':'BLOCKED','suite_id':suite['suite_id'],'error':str(error)})
        raise

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--config',type=Path,required=True);args=p.parse_args();main(args.config)
