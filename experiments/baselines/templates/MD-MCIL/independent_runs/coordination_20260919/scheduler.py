#!/usr/bin/env python3
"""Single appendable durable GPU queue. All contributors submit jobs under registry.lock."""
import argparse,fcntl,json,os,subprocess,sys,time,traceback
from pathlib import Path
ROOT=Path(__file__).resolve().parent

def read(p,default=None):
    try:return json.loads(Path(p).read_text())
    except FileNotFoundError:return default

def write(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_name(p.name+f'.{os.getpid()}.partial')
    with tmp.open('w') as f:json.dump(d,f,indent=2);f.flush();os.fsync(f.fileno())
    os.replace(tmp,p)

def identity(pid):
    try:return {'pid':pid,'start':Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]}
    except OSError:return None

def alive(proc):return bool(proc and identity(proc['pid'])==proc)

def free(gpu):
    try:
        lines=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
        return not lines
    except subprocess.SubprocessError:return False

def paused():
    owner=read(ROOT/'owner.json',{})
    paths=[ROOT/n for n in ('PAUSE','PAUSED','STOP','pause')]+[Path(p) for p in owner.get('pause_files',[])]
    for p in paths:
        if p.exists():return str(p)
    for p in owner.get('prior_queue_states',[]):
        s=read(p,{})
        if s.get('status') not in ('COMPLETED','TERMINAL_WITH_FAILURES'):return 'prior_queue_not_terminal:'+p
    return None

def worker(job_path,gpu,attempt):
    job=read(job_path);ident=job['id'];out=ROOT/'logs';out.mkdir(exist_ok=True)
    result=out/f'{ident}.attempt{attempt}.result.json'
    start=time.time();row={'id':ident,'attempt':attempt,'gpu':gpu,'started':start,'worker':identity(os.getpid()),'command':job['command']}
    write(out/f'{ident}.attempt{attempt}.worker.json',row)
    try:
        env={**os.environ,**job.get('env',{}),'CUDA_VISIBLE_DEVICES':('' if gpu == -1 else str(gpu)),'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','CUBLAS_WORKSPACE_CONFIG':':4096:8','PYTHONDONTWRITEBYTECODE':'1'}
        if gpu == -1:os.nice(19)
        fd=int(os.environ['COORD_GPU_LOCK_FD'])
        with (out/f'{ident}.attempt{attempt}.log').open('ab',buffering=0) as h:
            child=subprocess.Popen(job['command'],cwd=job['cwd'],env=env,stdout=h,stderr=subprocess.STDOUT,pass_fds=(fd,))
            row['child']=identity(child.pid);write(out/f'{ident}.attempt{attempt}.worker.json',row)
            code=child.wait()
        completion=read(job['completion_file'],{})
        success=code==0 and completion.get('status')==job.get('completion_status','COMPLETED')
        row.update(exit_code=code,status='COMPLETED' if success else 'FAILED',completion=completion)
    except BaseException as e:row.update(status='FAILED',error=repr(e),traceback=traceback.format_exc())
    row.update(finished=time.time(),wall_seconds=time.time()-start);write(result,row)

def run(once=False):
    lock=(ROOT/'scheduler.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    owner=read(ROOT/'owner.json',{});owner.update(status='RUNNING',process=identity(os.getpid()),scheduler=str(Path(__file__).resolve()));write(ROOT/'owner.json',owner)
    states=read(ROOT/'state.json',{}).get('jobs',{});children={}
    while True:
        with (ROOT/'registry.lock').open('a+') as registry:
            fcntl.flock(registry,fcntl.LOCK_EX)
            jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
            overrides=read(ROOT/'JOB_OVERRIDES.json',{}).get('jobs',{})
            jobs=[{**j,**overrides.get(j['id'],{})} for j in jobs]
        ids={j['id'] for j in jobs}
        for job in jobs:
            row=states.setdefault(job['id'],{'status':'PENDING','attempt':0});attempt=row['attempt']
            result=read(ROOT/'logs'/f'{job["id"]}.attempt{attempt}.result.json')
            if result:row.update(result)
            elif row['status']=='RUNNING' and not alive(row.get('worker')):
                w=read(ROOT/'logs'/f'{job["id"]}.attempt{attempt}.worker.json',{})
                if not alive(w.get('child')):row.update(status='FAILED',error='orphan without completion evidence; inspect logs before explicit resubmission')
            child=children.get(job['id'])
            if child is not None and child.poll() is not None:del children[job['id']]
        pause=paused()
        batch_pauses=read(ROOT/'BATCH_PAUSES.json',{})
        for job in sorted(jobs,key=lambda j:(j.get('priority',100),j['id'])):
            row=states[job['id']]
            if job.get('cancelled') and row['status'] not in ('RUNNING','COMPLETED','FAILED','BLOCKED'):
                row.update(status='CANCELLED',reason=job.get('reason','explicit cancellation'));continue
            if row['status'] in ('RUNNING','COMPLETED','FAILED','BLOCKED','CANCELLED'):continue
            deps=job.get('dependencies',[])
            if job.get('batch')=='baseline_three':
                fours=[j['id'] for j in jobs if j.get('batch')=='baseline_four']
                if len(fours)!=6:row.update(status='WAITING',reason='requires registration of all six four-stage baselines');continue
                deps=list(set(deps+fours))
            if pause:row.update(status='WAITING',reason=pause);continue
            if batch_pauses.get(job.get('batch'),{}).get('paused'):
                row.update(status='WAITING',reason='batch_paused:'+job['batch']);continue
            if any(states.get(d,{}).get('status') in ('FAILED','BLOCKED','CANCELLED') for d in deps):row.update(status='BLOCKED',reason='failed dependency');continue
            if any(states.get(d,{}).get('status')!='COMPLETED' for d in deps):row.update(status='WAITING',reason='dependencies');continue
            for gpu in ([-1] if job.get('resource')=='cpu' else job.get('allowed_gpus',[0,1])):
                if any(s.get('gpu')==gpu and s['status']=='RUNNING' for s in states.values()):continue
                gpu_lock=(ROOT/f'gpu{gpu}.lock').open('a+')
                try:fcntl.flock(gpu_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:gpu_lock.close();continue
                if gpu != -1 and not free(gpu):gpu_lock.close();continue
                attempt=row['attempt']+1
                env={**os.environ,'COORD_GPU_LOCK_FD':str(gpu_lock.fileno())}
                cmd=[sys.executable,str(Path(__file__).resolve()),'--worker',str(ROOT/'jobs'/f'{job["id"]}.json'),'--gpu',str(gpu),'--attempt',str(attempt)]
                child=subprocess.Popen(cmd,env=env,pass_fds=(gpu_lock.fileno(),),start_new_session=True)
                row.update(status='RUNNING',attempt=attempt,gpu=gpu,worker=identity(child.pid),launched=time.time());children[job['id']]=child
                # closing parent's descriptor does not release child's inherited flock
                gpu_lock.close();write(ROOT/'state.json',{'status':'RUNNING','jobs':states,'updated':time.time()});break
        write(ROOT/'state.json',{'status':'PAUSED' if pause else 'RUNNING','pause':pause,'batch_pauses':batch_pauses,'jobs':states,'updated':time.time(),'controller':identity(os.getpid())})
        if once:return
        time.sleep(10)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--once',action='store_true');p.add_argument('--worker');p.add_argument('--gpu',type=int);p.add_argument('--attempt',type=int);a=p.parse_args()
    if a.worker:worker(a.worker,a.gpu,a.attempt)
    else:run(a.once)
