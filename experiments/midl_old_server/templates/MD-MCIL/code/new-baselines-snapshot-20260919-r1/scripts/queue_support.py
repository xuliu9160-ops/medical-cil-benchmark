"""Operational guards kept separate from a frozen training checkout."""
from __future__ import annotations
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

CONTROL_ROOT = Path(__file__).resolve().parents[1]
# Load this one stdlib-only module without importing the maintenance remcil
# package into a controller that intentionally imports frozen training code.
_spec = importlib.util.spec_from_file_location('mdmcil_queue_lock', CONTROL_ROOT/'src/remcil/training/run_lock.py')
_locks = importlib.util.module_from_spec(_spec); _spec.loader.exec_module(_locks)
RunDirectoryLock = _locks.RunDirectoryLock
RunBusyError = _locks.RunBusyError
LOCK_FD_ENV = _locks.LOCK_FD_ENV


def control_identity():
    def git(*args):return subprocess.check_output(['git','-C',str(CONTROL_ROOT),*args]).decode().strip()
    return {'repository':str(CONTROL_ROOT),'commit':git('rev-parse','HEAD'),'dirty':bool(git('status','--porcelain'))}


def task_owner(task):
    if 'run_root' not in task:return None
    owners = _locks.live_cli_runs(task['run_root'])
    if len(owners)>1:raise RunBusyError(f'multiple live writers for {task["run_root"]}: {owners}')
    if owners:return owners[0]
    if _locks.lock_is_busy(task['run_root']):return {'pid':None,'gpu':task.get('required_gpu'),'lock_only':True}
    return None


def last_launch(assets, name):
    paths=list((Path(assets)/'logs').glob(name+'_attempt*.json'))
    if not paths:return None
    path=max(paths,key=lambda p:int(p.stem.rsplit('attempt',1)[1]))
    return json.loads(path.read_text())


def pin_recovery(task, assets):
    """Resume on the recorded physical GPU; do not silently change hardware."""
    checkpoint_dir=Path(task['run_root'])/'checkpoints'
    if checkpoint_dir.exists() and any(checkpoint_dir.glob('*.pt')):
        launch=last_launch(assets,task['name'])
        if not launch:raise RuntimeError(f'cannot establish recovery GPU for {task["name"]}')
        task['required_gpu']=launch['gpu']['index']
    return task


def inspect_jobs(suite):
    rows=[]
    for job in suite['jobs']:
        p=Path(job['run_root'])/'status.json'
        rows.append({'method':job['method'],'run_id':job['run_id'],'run_root':job['run_root'],
                     'live_owner':task_owner(job),'status':json.loads(p.read_text()) if p.exists() else {'status':'PENDING'}})
    return rows
