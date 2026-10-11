#!/usr/bin/env python3
"""Persistent two-worker queue: qualify, freeze, train, verify, then plot.

Each method runs its stages sequentially on one free GPU. Other users' GPU
processes are never terminated. New attempts retain the same frozen identity.
"""
from __future__ import annotations
import argparse, dataclasses, fcntl, gc, json, os, shlex, subprocess, sys, time
from pathlib import Path
import torch
from queue_support import (CONTROL_ROOT, RunDirectoryLock, RunBusyError, LOCK_FD_ENV,
                           task_owner, pin_recovery, inspect_jobs, control_identity)
_bootstrap=argparse.ArgumentParser(add_help=False)
_bootstrap.add_argument('--execution-root',type=Path,default=CONTROL_ROOT)
ROOT=_bootstrap.parse_known_args()[0].execution_root.resolve()
sys.path.insert(0,str(ROOT/'src'))
import importlib.util
_formal_spec=importlib.util.spec_from_file_location('_mdmcil_execution_formal_suite',ROOT/'scripts/formal_suite.py')
_formal=importlib.util.module_from_spec(_formal_spec);_formal_spec.loader.exec_module(_formal)
active_gpu_pids,capture_packages,closeout,gpu_information=(_formal.active_gpu_pids,_formal.capture_packages,_formal.closeout,_formal.gpu_information)
from remcil.cli.registry import build_method
from remcil.training.checkpoint import load_checkpoint, state_sha256
from remcil.training.provenance import append_event, git_state
from remcil.training.runner import RunPlan
from remcil.visualization.io import atomic_json, digest, utc
from exposure_coverage import verify_epoch_coverage, verify_suite_exposures


def command_environment(gpu):
    return {**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'CUBLAS_WORKSPACE_CONFIG':':4096:8',
            'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONPATH':str(ROOT/'src'),
            'PYTHONDONTWRITEBYTECODE':'1','PYTHONUNBUFFERED':'1','MPLCONFIGDIR':'/tmp/mdmcil_fourstage_mpl'}


def run_queue(tasks, gpus, launch, finished, update, interval=15):
    pending=list(tasks);running={};waiting={};failures=[]
    while pending or running or waiting:
        # Reconcile run IDs before considering any idle GPU. An old child can
        # outlive its queue and is not a subprocess of this controller.
        for task in list(pending):
            owner=task_owner(task)
            if owner:
                pending.remove(task)
                waiting[task['name']]={'task':task,'owner':owner,'started':time.monotonic()}
                update('WAITING_EXISTING',task=task['name'],owner=owner)
        for name,record in list(waiting.items()):
            task=record['task'];owner=task_owner(task)
            if owner:
                record['owner']=owner;continue
            del waiting[name]
            path=Path(task['run_root'])/'status.json'
            status=json.loads(path.read_text()) if path.exists() else {}
            if status.get('status')!='COMPLETED':
                failures.append({'task':name,'error':'existing writer exited without COMPLETED; inspect before retry'})
                update('TASK_FAILED',**failures[-1]);continue
            try:
                finished(task,record['owner'].get('gpu'),{**record,'adopted':True})
            except Exception as error:
                failures.append({'task':name,'verification_error':str(error)})
                update('TASK_FAILED',**failures[-1])
        for gpu,record in list(running.items()):
            rc=record['process'].poll()
            if rc is None:continue
            record['log_handle'].close();del running[gpu]
            if rc:
                failures.append({'task':record['task']['name'],'exit_code':rc,'log':str(record['log'])})
                update('TASK_FAILED',**failures[-1])
            else:
                try:finished(record['task'],gpu,record)
                except Exception as error:
                    failures.append({'task':record['task']['name'],'verification_error':str(error)})
                    update('TASK_FAILED',**failures[-1])
        if failures and not running and not waiting:
            raise RuntimeError('queue stopped after task failure: '+json.dumps(failures))
        if not failures:
            # Adopted children can still be initializing on the CPU and absent
            # from nvidia-smi. Reserve their assigned devices independently of
            # CUDA visibility; an unknown assignment reserves the whole pool.
            # Exited owners are verified synchronously above before dispatch.
            reserved=set()
            for record in waiting.values():
                owner_gpu=record['owner'].get('gpu')
                if owner_gpu is None:reserved.update(gpus)
                else:reserved.add(owner_gpu)
            for gpu in gpus:
                if gpu in running or gpu in reserved:continue
                info=gpu_information(gpu)
                if active_gpu_pids(info['uuid']):continue
                task=next((t for t in pending if t.get('required_gpu',gpu)==gpu),None)
                if task is None:continue
                try:record=launch(task,gpu)
                except RunBusyError:
                    # Another cooperating launcher won the directory lock.
                    # Reconcile it on the next iteration, never overwrite it.
                    continue
                pending.remove(task);record['task']=task;running[gpu]=record
        if pending or running or waiting:time.sleep(interval)


def verify_complete_states(plan,job):
    root=Path(job['run_root']);records=[]
    for index,stage in enumerate(plan.spec.stage_names):
        loaded=load_checkpoint(root/'checkpoints'/f'complete_{stage}.pt',plan.spec,expected_kind='resume',expected_stage=stage)
        assert loaded.consolidation_complete and loaded.epoch==plan.config.epochs_per_stage
        assert loaded.global_step==loaded.scheduler_state['total_steps']
        report=json.loads((root/'reports'/f'stage_{stage}.json').read_text())
        assert loaded.model_state_sha256==report['canonical_model_state_sha256']
        method=build_method(job['method_config'])[0];method.load_state_dict(loaded.method_state)
        state=method.state_dict();assert state_sha256(state)==state_sha256(loaded.method_state)
        if job['method'] in ['ewc','mas']:
            assert len(method.state)==index+1
            assert [e.stage for e in method.state]==list(plan.spec.stage_names[:index+1])
        if job['method'] in ['er','derpp']:
            streams={'replay'} if job['method']=='er' else {'dark','label'}
            assert set(state['memory']['draw_gen_states'])==streams
        coverage=None
        if plan.config.run_tier == 'formal':
            budget=json.loads((Path(plan.protocol_path).parent/'training_budget.json').read_text())
            expected=next(b for b in budget['stages'] if b['stage']==stage)
            assert loaded.global_step==expected['optimizer_steps']
            steps,remainder=divmod(expected['optimizer_steps'],plan.config.epochs_per_stage)
            assert not remainder
            coverage=verify_epoch_coverage(run_id=job['run_id'],method=job['method'],stage=stage,
                epochs=plan.config.epochs_per_stage,steps_per_epoch=steps,
                exposures_per_epoch=expected['exposures_per_epoch'],report=report,
                registry_path=Path(plan.config.output_dir)/'registry.jsonl')
        records.append({'stage':stage,'head':loaded.current_head_num_classes,'optimizer_steps':loaded.global_step,
            'method_state_sha256':state_sha256(state),'model_state_sha256':loaded.model_state_sha256,'consolidation_complete':True,'exposure_coverage':coverage})
        del loaded,method,state;gc.collect()
    return records


def freeze(suite,assets,git):
    plan=RunPlan.from_json(suite['plan'])
    gates=[Path(suite['data_gate']),Path(suite['protocol_crosscheck'])]
    assert all(json.loads(p.read_text())['status']=='PASS' for p in gates)
    qualifications=[Path(suite['qualification_root'])/f'qualification_gpu{gpu}.json' for gpu in suite['gpus']]
    for path in qualifications:
        result=json.loads(path.read_text());assert result['status']=='PASS' and result['git']==git
        assert [r['head'] for r in result['checks']]==[6,10,14,18]
    packages=assets/'environment_packages.json'
    if not packages.exists():capture_packages(suite['python'],packages)
    paths=[Path(suite['plan']),Path(suite['plan']).parent/'suite.json',Path(suite['visualization_config']),packages,*gates,*qualifications]
    release=Path(suite['release']);paths += [p for p in release.iterdir() if p.is_file() and p.suffix in ['.json','.yaml','.csv','.md']]
    paths += list((release/'assignments').glob('*.csv'))
    paths += [Path(j['method_config']) for j in suite['jobs']]
    paths += [Path(p) for p in suite['qualification_plans'].values()]
    paths += [assets/'method_qualification.json']
    methods={j['method']:build_method(j['method_config'])[0].describe()['hyperparameters'] for j in suite['jobs']}
    value={'readiness':'GO','utc':utc(),'git_commit':git['commit'],'git':git,'tag':suite['tag'],
        'benchmark_release':release.name,'protocol_sha256':plan.spec.protocol_sha256,'common_config_sha256':plan.config.config_sha256,
        'method_hyperparameters':methods,'data_config':plan.data,'budget_approval':suite['budget_approval'],'seed_set':[2027],
        'gpus':[gpu_information(g) for g in suite['gpus']],
        'execution':{'allowed_cuda_visible_devices':[str(g) for g in suite['gpus']],'amp':False,'ddp':False,'deterministic_algorithms':True,
                     'cudnn_deterministic':True,'cudnn_benchmark':False,'CUBLAS_WORKSPACE_CONFIG':':4096:8'},
        'environment':json.loads(qualifications[0].read_text())['environment'],'pretrained_weights':None,'initialization':'scratch','checkpoint_selection':'last_epoch',
        'files_sha256':{str(p):digest(p) for p in paths},'manifest_sha256':dict(plan.spec.data_binding.manifest_sha256),
        'recovery_granularity':'epoch boundary or completed consolidation boundary',
        'cross_gpu_policy':'same configuration and initialization; no cross-GPU bitwise claim; T0 results merged only after actual equality checks',
        'method_qualification':str(assets/'method_qualification.json')}
    assert git_state()==git and not git['dirty']
    subprocess.run(['git','-C',str(ROOT),'-c','user.name=Codex','-c','user.email=codex@localhost','tag','-a',suite['tag'],git['commit'],'-m','MD-MCIL four-stage formal release: data and both GPU gates passed'],check=True)
    atomic_json(suite['freeze'],value);append_event(suite['registry'],{'event_type':'release_freeze','status':'GO','freeze':suite['freeze'],'git_commit':git['commit']})


def main(config_path):
    suite=json.loads(config_path.read_text());assets=config_path.parent;initial=git_state();control=control_identity()
    assert not control['dirty'],'controller must be committed before execution'
    if ROOT!=CONTROL_ROOT and not Path(suite['freeze']).exists():
        raise RuntimeError('external controller requires an existing frozen training release')
    assert not initial['dirty'],'formal candidate must be clean before GPU qualification'
    lock=(assets/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state={'suite_id':suite['suite_id'],'pid':os.getpid(),'git':initial,'controller_git':control,'jobs':{j['method']:'PENDING' for j in suite['jobs']}}
    def update(phase,**detail):
        state.update(phase=phase,utc=utc(),**detail);atomic_json(assets/'status.json',state)
        (assets/'CURRENT_STATUS.md').write_text('# Four-stage suite status\n\nPhase: '+phase+'\n\nUpdated UTC: '+state['utc']+'\n\nCode: '+initial['commit']+'\n\n'+json.dumps(state,indent=2)+'\n')
        append_event(suite['registry'],{'event_type':'four_stage_suite','suite_id':suite['suite_id'],'phase':phase,**detail})
        print(json.dumps({'phase':phase,**detail}),flush=True)
    def launch(task,gpu):
        assert git_state()==initial,'source changed during frozen execution'
        assert control_identity()==control,'controller changed during execution'
        logs=assets/'logs';logs.mkdir(exist_ok=True)
        attempt=1
        while (logs/f'{task["name"]}_attempt{attempt}.log').exists():attempt+=1
        path=logs/f'{task["name"]}_attempt{attempt}.log'
        cmd=[suite['python'],'-u','-B',*task['args']]
        guard=RunDirectoryLock(task['run_root']) if 'run_root' in task else None
        if guard is not None:guard.__enter__()
        try:
            handle=path.open('x');env=command_environment(gpu);env.pop(LOCK_FD_ENV,None)
            if guard is not None:env[LOCK_FD_ENV]=str(guard.fd)
            try:
                child=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,
                    start_new_session=True,pass_fds=() if guard is None else (guard.fd,))
            except BaseException:
                handle.close();raise
        finally:
            if guard is not None:guard.__exit__(None,None,None)
        # The child inherited the lock FD; it survives controller death even
        # when that child executes an older, unchanged training release.
        info={'name':task['name'],'pid':child.pid,'gpu':gpu_information(gpu),'command':shlex.join(cmd),'log':str(path),'attempt':attempt,'started_utc':utc(),'controller_git':control,'execution_git':initial}
        atomic_json(logs/f'{task["name"]}_attempt{attempt}.json',info)
        if task['name'] in state['jobs']:state['jobs'][task['name']]='RUNNING'
        update('RUNNING',task=task['name'],child_pid=child.pid,gpu=gpu,log=str(path))
        return {'process':child,'log_handle':handle,'log':path,'info':info,'started':time.monotonic()}
    try:
        if not Path(suite['freeze']).exists():
            qualification=[]
            for gpu in suite['gpus']:
                result=Path(suite['qualification_root'])/f'qualification_gpu{gpu}.json'
                if result.exists():
                    assert json.loads(result.read_text())['git']==initial
                    continue
                qualification.append({'name':f'qualification_gpu{gpu}','required_gpu':gpu,
                    'args':['scripts/qualify_release.py','--plan',suite['qualification_plans'][str(gpu)],'--output',str(result)]})
            # Pin each hardware gate to its own GPU. Different worker speeds
            # must not move both qualifications onto the same device.
            running=[]
            for task in qualification:
                gpu=task['required_gpu']
                while active_gpu_pids(gpu_information(gpu)['uuid']):update('WAITING_GPU',gpu=gpu);time.sleep(15)
                record=launch(task,gpu);running.append(record)
            for record in running:
                rc=record['process'].wait();record['log_handle'].close()
                if rc:raise RuntimeError('GPU qualification failed: '+str(record['log']))
            method_records=[];tasks=[]
            for name in suite['qualification_methods']:
                job=next(j for j in suite['jobs'] if j['method']==name)
                qplan=suite['qualification_plans']['0'];qp=RunPlan.from_json(qplan);run_id=qp.config.run_id+'_'+name
                root=Path(qp.config.output_dir)/run_id
                tasks.append({'name':'qualification_'+name,'method':name,'method_config':job['method_config'],'run_id':run_id,'run_root':str(root),
                    'args':['-m','remcil.cli.run','--plan',qplan,'--method',job['method_config'],'--run-id',run_id]})
            def method_finished(task,gpu,record):
                qplan=RunPlan.from_json(suite['qualification_plans']['0'])
                assert json.loads((Path(task['run_root'])/'status.json').read_text())['status']=='COMPLETED'
                verified=verify_complete_states(qplan,task)
                method_records.append({'method':task['method'],'gpu':gpu,'status':'PASS','stages':verified})
                atomic_json(assets/'method_qualification.json',{'status':'PASS' if len(method_records)==len(tasks) else 'RUNNING','methods':method_records})
            run_queue(tasks,suite['gpus'],launch,method_finished,update)
            freeze(suite,assets,initial);update('GO',freeze=suite['freeze'])
        else:
            frozen=json.loads(Path(suite['freeze']).read_text());assert frozen['git']==initial
            for p,h in frozen['files_sha256'].items():assert digest(p)==h,'frozen file changed'
        plan=RunPlan.from_json(suite['plan']);pending=[]
        for job in suite['jobs']:
            task={**job,'name':job['method'],'args':['-m','remcil.cli.run','--plan',suite['plan'],'--method',job['method_config'],'--run-id',job['run_id']]}
            pin_recovery(task,assets)
            if task.get('required_gpu') is not None and task['required_gpu'] not in suite['gpus']:
                raise RuntimeError('recorded recovery GPU is outside configured workers')
            if task_owner(task):
                pending.append(task);continue
            completed=assets/(job['method']+'_closeout.json')
            if completed.exists() and (assets/(job['method']+'_complete_state_check.json')).exists():
                assert json.loads(completed.read_text())['status']=='PASS'
                assert json.loads((assets/(job['method']+'_complete_state_check.json')).read_text())['status']=='PASS'
                state['jobs'][job['method']]='COMPLETED';continue
            status_path=Path(job['run_root'])/'status.json'
            if status_path.exists() and json.loads(status_path.read_text())['status']=='COMPLETED':
                states=verify_complete_states(plan,job)
                atomic_json(assets/(job['method']+'_complete_state_check.json'),{'status':'PASS','stages':states})
                if not completed.exists():closeout(plan,job,completed)
                state['jobs'][job['method']]='COMPLETED';continue
            pending.append(task)
        def finished(job,gpu,record):
            update('VERIFYING',task=job['method'],gpu=gpu)
            states=verify_complete_states(plan,job)
            closeout(plan,job,assets/(job['method']+'_closeout.json'))
            atomic_json(assets/(job['method']+'_complete_state_check.json'),{'status':'PASS','stages':states})
            state['jobs'][job['method']]='COMPLETED'
            update('METHOD_COMPLETE',task=job['method'],gpu=gpu,queue_observed_wall_seconds=time.monotonic()-record['started'],adopted=record.get('adopted',False))
        run_queue(pending,suite['gpus'],launch,finished,update)
        # Also cover runs completed by an older controller whose cached PASS
        # predates this coverage check. Preserve those old closeout files.
        coverage=verify_suite_exposures(suite);coverage_path=assets/'exposure_coverage_v1.json'
        if coverage_path.exists():
            assert json.loads(coverage_path.read_text())==coverage,'existing exposure evidence differs; retain it and inspect'
        else:
            with coverage_path.open('x') as handle:json.dump(coverage,handle,indent=2);handle.write('\n')
        update('TRAINING_AND_VERIFICATION_COMPLETE',exposure_coverage=str(coverage_path))
        # Rendering runs separately: a figure failure does not change the status
        # of any completed training run or its immutable checkpoints.
        with (assets/'logs/plotting.log').open('a') as handle:
            subprocess.run([suite['python'],'-B','scripts/plot_four_stage.py','--suite',str(config_path),'--output',suite['figure_output']],
                           cwd=ROOT,env=command_environment(''),stdout=handle,stderr=subprocess.STDOUT,check=True)
        update('COMPLETED',figures=suite['figure_output'])
    except Exception as error:
        update('NEEDS_ATTENTION',error=str(error));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',type=Path,required=True)
    p.add_argument('--execution-root',type=Path,default=CONTROL_ROOT,help='unchanged frozen training checkout; controller remains separately identified')
    p.add_argument('--inspect',action='store_true',help='read live run owners/status once; never acquire queue lock or launch jobs')
    a=p.parse_args()
    if a.inspect:
        print(json.dumps({'controller':control_identity(),'execution':git_state(),'jobs':inspect_jobs(json.loads(a.config.read_text()))},indent=2))
    else:main(a.config)
