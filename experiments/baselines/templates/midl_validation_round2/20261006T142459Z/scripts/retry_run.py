from common import *
name=sys.argv[1];assert name in [j['name'] for j in read(R/'configs/c_matrix.json')]
identity=R/'queue/identity.json'
if identity.exists():
 d=read(identity)
 try:live=Path(f"/proc/{d['pid']}/stat").read_text().rsplit(')',1)[1].split()[19]==d['start']
 except OSError:live=False
 if live:raise SystemExit('Controller is still active. This recovery command applies after its queue reaches terminal state; it does not interrupt live training.')
old_completion=R/'outputs/T_completion.json'
if old_completion.exists():
 write(R/'recovery'/f'T_completion_before_retry_{utc().replace(":","-")}.json',read(old_completion));old_completion.unlink()
p=R/'queue'/f'{name}.json';old=read(p);assert old['status']=='FAILED';write(R/'recovery'/f'{name}_{utc().replace(":", "-")}.json',old);write(p,{'status':'RECOVERABLE_INTERRUPTION','name':name,'utc':utc(),'same_frozen_experiment':True,'previous_failure_archived':True});os.execv(sys.executable,[sys.executable,'-B',str(R/'scripts/start.py')])
