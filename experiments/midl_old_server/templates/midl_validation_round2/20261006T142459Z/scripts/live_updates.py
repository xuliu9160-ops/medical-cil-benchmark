from common import *
# Read-only: native engine emits epoch_complete after saving resume checkpoint.
rows=[]
for j in read(R/'configs/c_matrix.json'):
 p=R/'logs'/f"{j['name']}_train.log";saved={};events=[]
 if p.exists():
  for line in p.read_text().splitlines():
   if 'run progress: ' not in line:continue
   try:d=json.loads(line.split('run progress: ',1)[1])
   except json.JSONDecodeError:continue
   if d.get('event_type')=='epoch_complete' and d.get('stage')!='T0':saved[d['stage']]=max(saved.get(d['stage'],0),d['global_step'])
 for stage in ['T1','T2','T3']:
  p=R/'runs'/j['name']/'reports'/f'stage_{stage}.json'
  if p.exists():saved[stage]=max(saved.get(stage,0),read(p)['optimizer_steps'])
 rows.append({'run':j['name'],'GPU':j['physical_gpu'],'saved_epoch_updates':sum(saved.values()),'by_stage':saved})
print(json.dumps({'utc':utc(),'definition':'native epoch_complete logged after checkpoint write; current unsaved steps excluded','formal_saved_updates_including_partial_stages':sum(x['saved_epoch_updates'] for x in rows),'runs':rows},indent=2))
