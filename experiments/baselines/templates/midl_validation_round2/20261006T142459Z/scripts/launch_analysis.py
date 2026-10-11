from common import *
p=R/'queue/analysis_identity.json'
if p.exists():
 d=read(p)
 try:live=str(R/'scripts/analysis_worker.py') in Path(f"/proc/{d['pid']}/cmdline").read_bytes().replace(b'\0',b' ').decode()
 except OSError:live=False
 if live:print('Existing analysis worker active',d['pid']);sys.exit(0)
env={**os.environ,'OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','MKL_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
with (R/'logs/analysis_worker.log').open('ab') as f:c=subprocess.Popen([str(P/'environment/venv/bin/python'),'-B',str(R/'scripts/analysis_worker.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
print('Detached analysis worker',c.pid)
