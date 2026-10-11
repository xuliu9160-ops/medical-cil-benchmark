from common import *
import ast,time
identity_path=R/'queue/identity.json'
if identity_path.exists():
 d=read(identity_path)
 try:live=Path(f"/proc/{d['pid']}/stat").read_text().rsplit(')',1)[1].split()[19]==d['start']
 except OSError:live=False
 if live:print('Existing controller active',d['pid']);sys.exit(0)
for p in (R/'scripts').glob('*.py'):ast.parse(p.read_text(),str(p))
jobs=read(R/'configs/c_matrix.json');assert len(jobs)==12 and all('expected_model_hash' in j for j in jobs)
files=[R/'scripts'/n for n in ['common.py','c_runtime.py','c_acceptance.py','controller.py','family_gate.py','gate_measure.py','test_job.py','evaluate_a.py']]+list((R/'configs').glob('*_plan.json'))
freeze={'utc':utc(),'plan_sha256':sha(R/'plan.json'),'jobs':jobs,'formal_updates':217440,'new_T0_updates':0,'files':{str(p.relative_to(R)):sha(p) for p in files},'code_integrity_sha256':sha(R/'evidence/formal_copy_integrity.json'),'technical_acceptance':'mandatory each family x seed before first formal job; second verifies coefficient after state load','adoption_sha256':sha(R/'reference_adoption_map.json')}
if not (R/'training_freeze.json').exists():write(R/'training_freeze.json',freeze)
else:assert read(R/'training_freeze.json')['files']==freeze['files'],'frozen code changed; record explicit repair before restart'
(R/'training_freeze.sha256').write_text(sha(R/'training_freeze.json')+'  training_freeze.json\n')
env={**os.environ,'OMP_NUM_THREADS':'1','MKL_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1','TMPDIR':str(R/'tmp'),'MPLCONFIGDIR':str(R/'tmp/mpl')}
with (R/'logs/controller.log').open('ab') as f:c=subprocess.Popen([str(P/'environment/venv/bin/python'),'-B',str(R/'scripts/controller.py')],cwd=R,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
write(R/'queue/launch.json',{'utc':utc(),'pid':c.pid,'detached':True});print('detached controller',c.pid)
