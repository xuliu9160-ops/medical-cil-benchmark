#!/usr/bin/env python3
"""Persistent dependency queue: one whole logical sequence per available GPU.

Controller/run locks survive orphaning. Adopted CPU-initializing jobs reserve
assigned GPUs even before nvidia-smi sees them. Unknown-device owners block
allocation conservatively. Failed independent methods never cancel siblings.
"""
import argparse,fcntl,json,os,shlex,subprocess,sys,time
from pathlib import Path
from remcil.training.run_lock import RunDirectoryLock,LOCK_FD_ENV,lock_is_busy,lock_path,process_identity
from remcil.training.runner import _write_json
from remcil.training.provenance import append_event,git_state
from cr_suite_support import read,freeze,sha

TERMINAL={'COMPLETED','FAILED','BLOCKED'}


def alive(identity):
    if not identity:return False
    current=process_identity(identity['pid'])
    return current is not None and current['start_ticks']==identity['start_ticks']


def reserved_gpus(states,gpus):
    """All live/adopted tasks reserve devices independently of GPU compute visibility."""
    reserved=set()
    for row in states.values():
        if row.get('status') in ('RUNNING','WAITING_EXISTING'):
            device=row.get('gpu')
            if device not in gpus:return set(gpus)
            reserved.add(device)
    return reserved


def dependency_state(task,states,special):
    for name in task['dependencies']:
        state=special.get(name,states.get(name,{}).get('status'))
        if state in ('FAILED','BLOCKED'):return 'BLOCKED',name
        if state!='COMPLETED':return ('WAITING_PROTOCOL' if name.startswith('protocol:') else 'WAITING_DEPENDENCY'),name
    return 'READY',None


def joint_state(suite):
    rows=[];all_terminal=True
    for job in suite['joint_dependencies']:
        owners=[]
        # Identify by exact config argument, not just a historic PID.
        for p in Path('/proc').iterdir():
            if not p.name.isdigit():continue
            try:
                args=(p/'cmdline').read_bytes().decode().split('\0')
                if 'remcil.references.joint' in args and job['config'] in args:
                    identity=process_identity(int(p.name))
                    if identity:owners.append(identity)
            except (OSError,UnicodeDecodeError):continue
        busy=lock_is_busy(job['run_root'])
        statusfile=Path(job['run_root'])/'status.json'
        status=read(statusfile) if statusfile.exists() else {}
        active=bool(owners) or busy
        all_terminal &= not active
        actual=status.get('status','UNKNOWN')
        if not active and actual not in ('COMPLETED','FAILED'):actual='TERMINATED_WITHOUT_COMPLETION'
        rows.append({'name':job['name'],'state':actual,'live_processes':owners,'run_lock_busy':busy,'run_root':job['run_root']})
    return all_terminal,rows


def gpu_free(index):
    # Include memory evidence for non-compute allocations; never compete with another user.
    text=subprocess.check_output(['nvidia-smi',f'--id={index}','--query-gpu=uuid,memory.used','--format=csv,noheader,nounits'],text=True).strip().split(',')
    uuid,memory=text[0].strip(),int(text[1])
    processes=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
    occupied=any(line.split(',')[0].strip()==uuid for line in processes.splitlines())
    return not occupied and memory<1024


def completion_evidence(task):
    root=Path(task['run_root'])
    if task['kind']=='resource':return (root/'qualification.json').exists() and read(root/'qualification.json').get('status')=='PASS'
    if not (root/'status.json').exists() or read(root/'status.json').get('status')!='COMPLETED':return False
    if not (root/'verification.json').exists() or read(root/'verification.json').get('status')!='PASS':return False
    from remcil.training.runner import RunPlan
    plan=RunPlan.from_json(task['plan'])
    stages=plan.spec.stage_names[:1] if task['kind']=='shared_t0' else plan.spec.stage_names
    return all((root/'checkpoints'/f'complete_{s}.pt').exists()
               and (root/'checkpoints'/f'canonical_{s}.pt').exists()
               and (root/'predictions'/f'test_{s}.parquet').exists()
               and (root/'metrics'/f'test_{s}_per_class.json').exists() for s in stages)


def run(suite_path,once=False):
    suite_path=Path(suite_path).resolve();suite=read(suite_path);root=Path(suite['root']);code=Path(suite['code_root'])
    guard=(root/'queue.lock').open('a+');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    release=read(root/'code_release.json');current=git_state()
    if current['dirty'] or current['commit']!=release['git']['commit']:raise ValueError('controller execution release mismatch')
    import xml.etree.ElementTree as ET
    tests=ET.parse(suite['cpu_validation']).getroot()
    if any(int(s.attrib.get('failures',0))+int(s.attrib.get('errors',0)) for s in tests.iter('testsuite')):raise ValueError('CPU gate failed')
    protocols={}
    for group,record in release['protocols'].items():
        path=Path(record['protocol_path'])
        protocols['protocol:'+group]=('WAITING_PROTOCOL' if not path.exists() else
            'COMPLETED' if sha(path)==record['protocol_file_sha256'] else 'BLOCKED')
    payload=read(root/'queue_state.json');states=payload['tasks'];children={};last_snapshot=None
    tasks=sorted(suite['tasks'],key=lambda t:(t['priority'],t['id']))
    def event(kind,**data):append_event(root/'registry.jsonl',{'event':kind,'controller_pid':os.getpid(),**data})
    _write_json(root/'controller.json',{'process':process_identity(os.getpid()),'command':shlex.join(sys.argv),'cwd':str(code),'git':current})
    event('controller_start')
    while True:
        # Reconcile every run lock and persistent child exit record before dispatch.
        for task in tasks:
            row=states[task['id']]
            attempt=row.get('attempt',0)
            childfile=root/'logs'/f'{task["id"]}_attempt{attempt}_child.json'
            if childfile.exists():
                child=read(childfile);row['process']=child['process'];row['gpu']=int(child['gpu'])
            locked=lock_is_busy(task['run_root'])
            live=alive(row.get('process'))
            if live or locked:
                row['status']='RUNNING' if task['id'] in children else 'WAITING_EXISTING'
                if not live and locked:
                    try:
                        owner=read(lock_path(task['run_root']))
                        env=(Path('/proc')/str(owner['pid'])/'environ').read_bytes().split(b'\0')
                        gpu=next(x.split(b'=',1)[1].decode() for x in env if x.startswith(b'CUDA_VISIBLE_DEVICES='))
                        row['gpu']=int(gpu) if gpu.isdigit() else None
                    except (OSError,StopIteration,ValueError,KeyError):row['gpu']=None
                continue
            exitfile=root/'logs'/f'{task["id"]}_attempt{attempt}_exit.json'
            if task['id'] in children:
                child,handle=children[task['id']]
                if child.poll() is None:continue
                handle.close();del children[task['id']]
            if exitfile.exists():
                exited=read(exitfile)
                if exited['exit_code']==0 and completion_evidence(task):row['status']='COMPLETED'
                elif exited.get('transient') and attempt<2:
                    row.update(status='PENDING',retry_reason=exited.get('error'),required_gpu=row.get('gpu'))
                else:row.update(status='FAILED',error=exited.get('error','exit/evidence mismatch'))
            elif attempt and row.get('status') in ('RUNNING','WAITING_EXISTING'):
                # A vanished process alone is never success. One bounded same-device
                # epoch-boundary retry is allowed for an orphaned interrupted process.
                if attempt<2:row.update(status='PENDING',retry_reason='process exited without final record',required_gpu=row.get('gpu'))
                else:row.update(status='FAILED',error='process disappeared without exit evidence')
        joints_done,joints=joint_state(suite)
        resource_status=[states[f'resource_gpu{g}']['status'] for g in suite['gpus']]
        special={**protocols,'joint_terminal':'COMPLETED' if joints_done else 'WAITING_DEPENDENCY'}
        if all(s=='COMPLETED' for s in resource_status):
            frozen=freeze(suite);special['resource_freeze']='COMPLETED'
            if not frozen['candidate_admitted']:
                for task in tasks:
                    if task['method'].startswith('cr_') and states[task['id']]['status'] not in TERMINAL:
                        states[task['id']].update(status='BLOCKED',error='q=100 still exceeds frozen resource ratio ceiling')
        elif any(s in ('FAILED','BLOCKED') for s in resource_status):special['resource_freeze']='BLOCKED'
        else:special['resource_freeze']='WAITING_DEPENDENCY'
        a_terminal=all(states[t['id']]['status'] in TERMINAL for t in tasks if t['kind']=='sequence' and t['batch']=='A')
        special['batch_A_terminal']='COMPLETED' if a_terminal else 'WAITING_DEPENDENCY'
        reserved=reserved_gpus(states,suite['gpus'])
        for task in tasks:
            row=states[task['id']]
            if row['status'] in TERMINAL|{'RUNNING','WAITING_EXISTING'}:continue
            readiness,reason=dependency_state(task,states,special)
            row.update(status=readiness,waiting_for=reason)
            if readiness!='READY':continue
            required=row.get('required_gpu',task.get('required_gpu'))
            available=[g for g in suite['gpus'] if g not in reserved and (required is None or required==g) and gpu_free(g)]
            if not available:row['status']='PENDING';continue
            gpu=available[0];lock=RunDirectoryLock(task['run_root'])
            try:lock.__enter__()
            except Exception as error:
                row.update(status='WAITING_EXISTING',gpu=None,error=repr(error));reserved=set(suite['gpus']);continue
            try:
                attempt=row.get('attempt',0)+1
                command=[suite['python'],'-u','-B',str(code/'scripts/cr_job.py'),'--suite',str(suite_path),'--task',task['id'],'--attempt',str(attempt)]
                log=root/'logs'/f'{task["id"]}_attempt{attempt}.log';handle=log.open('xb')
                env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                     'PYTHONPATH':str(code/'src')+':'+str(code/'scripts'),'PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8',LOCK_FD_ENV:str(lock.fd)}
                # Persist assigned GPU/attempt BEFORE spawn. An orphaned inherited
                # directory lock still reserves this GPU if spawn bookkeeping fails.
                row.update(status='RUNNING',attempt=attempt,gpu=gpu,log=str(log),command=shlex.join(command),process=None)
                _write_json(root/'queue_state.json',{'status':'RUNNING','tasks':states})
                child=subprocess.Popen(command,cwd=code,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(lock.fd,))
                row['process']=process_identity(child.pid);children[task['id']]=(child,handle);reserved.add(gpu)
                _write_json(root/'logs'/f'{task["id"]}_attempt{attempt}_launch.json',dict(row,started_unix=time.time(),code_commit=current['commit']))
                event('launched',task=task['id'],**row)
            finally:lock.__exit__(None,None,None)
        payload={'status':'RUNNING','controller_pid':os.getpid(),'joint_dependencies':joints,'special_dependencies':special,'tasks':states}
        finished=all(row['status'] in TERMINAL for row in states.values())
        if finished:payload['status']='TERMINAL_WITH_FAILURES' if any(row['status']!='COMPLETED' for row in states.values()) else 'COMPLETED'
        _write_json(root/'queue_state.json',payload)
        snapshot=json.dumps({k:v['status'] for k,v in states.items()},sort_keys=True)
        if snapshot!=last_snapshot:
            print(json.dumps({'time':time.time(),'states':json.loads(snapshot),'joint_terminal':joints_done}),flush=True);last_snapshot=snapshot
        # Postprocessing is independent: failed plotting never changes training status.
        for batch in ['A','B']:
            selected=[t for t in tasks if t['kind']=='sequence' and t['batch']==batch]
            marker=root/'reports'/f'batch_{batch}_postprocess.json'
            if all(states[t['id']]['status'] in TERMINAL for t in selected) and not marker.exists():
                command=[suite['python'],'-B',str(code/'scripts/plot_cr_suite.py'),'--suite',str(suite_path),'--batch',batch]
                with (root/'logs'/f'plot_batch_{batch}.log').open('ab') as handle:
                    completed=subprocess.run(command,cwd=code,env={**os.environ,'CUDA_VISIBLE_DEVICES':'','PYTHONPATH':str(code/'src')+':'+str(code/'scripts')},stdout=handle,stderr=subprocess.STDOUT)
                _write_json(marker,{'exit_code':completed.returncode,'status':'COMPLETED' if completed.returncode==0 else 'FAILED','command':shlex.join(command)})
        if finished or once:break
        time.sleep(30)
    event('controller_exit',status=payload['status'])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--once',action='store_true');a=p.parse_args();run(a.suite,a.once)
