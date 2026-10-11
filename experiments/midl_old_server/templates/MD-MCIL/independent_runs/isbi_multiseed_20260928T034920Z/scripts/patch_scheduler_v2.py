"""Minimal queue controls and CPU resource lane; training workers unchanged."""
from pathlib import Path
import difflib
from runtime import B,R
Q=R/'independent_runs/coordination_20260919';V=B/'revisions/isbi_v2_20261003';p=Q/'scheduler.py';s=p.read_text()
if 'JOB_OVERRIDES.json' not in s:
 old=s
 s=s.replace("'CUDA_VISIBLE_DEVICES':str(gpu)","'CUDA_VISIBLE_DEVICES':('' if gpu == -1 else str(gpu))")
 s=s.replace("fd=int(os.environ['COORD_GPU_LOCK_FD'])", "if gpu == -1:os.nice(19)\n        fd=int(os.environ['COORD_GPU_LOCK_FD'])")
 s=s.replace("jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]", """jobs=[read(p) for p in sorted((ROOT/'jobs').glob('*.json'))]
            overrides=read(ROOT/'JOB_OVERRIDES.json',{}).get('jobs',{})
            jobs=[{**j,**overrides.get(j['id'],{})} for j in jobs]""")
 s=s.replace("if row['status'] in ('RUNNING','COMPLETED','FAILED','BLOCKED'):continue", """if job.get('cancelled') and row['status'] not in ('RUNNING','COMPLETED','FAILED','BLOCKED'):
                row.update(status='CANCELLED',reason=job.get('reason','explicit cancellation'));continue
            if row['status'] in ('RUNNING','COMPLETED','FAILED','BLOCKED','CANCELLED'):continue""")
 s=s.replace("in ('FAILED','BLOCKED') for d in deps", "in ('FAILED','BLOCKED','CANCELLED') for d in deps")
 s=s.replace("for gpu in job.get('allowed_gpus',[0,1]):", "for gpu in ([-1] if job.get('resource')=='cpu' else job.get('allowed_gpus',[0,1])):")
 s=s.replace("if not free(gpu):gpu_lock.close();continue", "if gpu != -1 and not free(gpu):gpu_lock.close();continue")
 compile(s,str(p),'exec');(V/'scheduler_v2.patch').write_text(''.join(difflib.unified_diff(old.splitlines(True),s.splitlines(True),fromfile='scheduler.before',tofile='scheduler.v2')))
 tmp=p.with_suffix('.v2.tmp');tmp.write_text(s);tmp.replace(p)
 print('PATCHED only controller; existing workers will not be signalled')
else:print('Already patched')
