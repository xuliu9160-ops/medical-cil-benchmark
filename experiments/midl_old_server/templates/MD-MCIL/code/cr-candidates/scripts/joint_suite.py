#!/usr/bin/env python3
"""Run two fixed-device Joint references using the tested restart-safe queue."""
import argparse,fcntl,json,os,shlex,subprocess,sys,time
from pathlib import Path
from four_stage_suite import run_queue
from queue_support import RunDirectoryLock,LOCK_FD_ENV,control_identity
from remcil.training.runner import _write_json
from remcil.training.provenance import append_event
ROOT=Path(__file__).resolve().parents[1]


def run(suite_path):
    suite_path=Path(suite_path).resolve();out=suite_path.parent;suite=json.loads(suite_path.read_text())
    logs=out/'logs';logs.mkdir(exist_ok=True)
    identity=control_identity()
    if identity['dirty']:raise ValueError('Joint controller requires clean code')
    lock=(out/'queue.lock').open('a+')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    tasks=[]
    for job in suite['jobs']:
        status_path=Path(job['run_root'])/'status.json'
        status=json.loads(status_path.read_text()) if status_path.exists() else {}
        if status.get('status')=='COMPLETED':continue
        tasks.append({**job,'name':job['protocol'],'required_gpu':job['gpu']})
    def update(event,**kw):
        record={'suite_id':suite['suite_id'],'event_type':event,'pid':os.getpid(),'controller':identity,**kw}
        _write_json(out/'status.json',record);append_event(out/'registry.jsonl',record)
        print(json.dumps(record),flush=True)
    def launch(task,gpu):
        guard=RunDirectoryLock(task['run_root']);guard.__enter__()
        try:
            resume=Path(task['run_root'],'checkpoints/resume.pt').exists()
            count=len(list(logs.glob(task['name']+'_attempt*.json')))+1
            command=[sys.executable,'-u','-B','-m','remcil.references.joint','--config',task['config']]+(['--resume'] if resume else [])
            env={**os.environ,'CUDA_VISIBLE_DEVICES':str(gpu),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1',
                'PYTHONPATH':str(ROOT/'src'),'PYTHONDONTWRITEBYTECODE':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8',LOCK_FD_ENV:str(guard.fd)}
            path=logs/f'{task["name"]}_attempt{count}.log';handle=path.open('xb')
            child=subprocess.Popen(command,cwd=ROOT,env=env,stdout=handle,stderr=subprocess.STDOUT,start_new_session=True,pass_fds=(guard.fd,))
            record={'run_id':task['run_id'],'pid':child.pid,'gpu':gpu,'command':shlex.join(command),'cwd':str(ROOT),'resume':resume,
                'attempt':count,'log':str(path),'controller':identity,'started_unix':time.time()}
            _write_json(logs/f'{task["name"]}_attempt{count}.json',record);update('STARTED',**record)
            return {'process':child,'log_handle':handle,'log':str(path),'started':time.monotonic()}
        finally:guard.__exit__(None,None,None)
    def finished(task,gpu,record):
        root=Path(task['run_root']);status=json.loads((root/'status.json').read_text());cfg=json.loads(Path(task['config']).read_text())
        if status['status']!='COMPLETED' or status['matched_updates']!=cfg['matched_steps']:raise ValueError('incomplete Joint result')
        for path in ['checkpoints/complete.pt','checkpoints/matched.pt','checkpoints/matched_resume.pt','predictions/test_matched.parquet','reports/results.json']:
            if not (root/path).is_file():raise ValueError('missing '+path)
        update('RUN_COMPLETED',run_id=task['run_id'],gpu=gpu,updates=status['total_updates'])
    try:
        run_queue(tasks,[0,1],launch,finished,update,interval=15)
        update('POSTPROCESSING')
        command=[sys.executable,'-B',str(ROOT/'scripts/plot_joint_references.py'),'--suite',str(suite_path)]
        with (logs/'postprocess.log').open('ab') as handle:subprocess.run(command,cwd=ROOT,stdout=handle,stderr=subprocess.STDOUT,check=True)
        update('COMPLETED')
    except Exception as error:
        update('FAILED',error=repr(error));raise

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);a=p.parse_args();run(a.suite)
