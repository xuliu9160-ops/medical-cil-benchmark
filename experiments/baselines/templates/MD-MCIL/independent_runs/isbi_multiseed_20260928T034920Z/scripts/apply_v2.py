"""Idempotent user-authorized ISBI v2 manifest and queue-control revision."""
import sys,json,copy,datetime,fcntl,os,csv
from pathlib import Path
from runtime import B,R,read,write
Q=R/'independent_runs/coordination_20260919';V=B/'revisions/isbi_v2_20261003';PRE=V/'before'/B.relative_to(R);PREFIX='isbi_20260928T034920Z'
def qid(r):return PREFIX+'_'+r
retry={x['original_job_id']:x['replacement_job_id'] for x in read(B/'queue/retries_r2.json')}
def effective(r):return retry.get(qid(r),qid(r))
def excluded(x):return (x['family'] in ['three','exposure'] and x['method'] in ['vanilla','er','derpp']) or x['family']=='delayed' or (x['family']=='shared5' and x['method']=='vanilla')
def csvwrite(p,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r));p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def main():
 oldmodels=read(PRE/'models.json');oldjobs=read(PRE/'all_jobs.json');oldrefs=read(PRE/'references.json');q=read(Q/'state.json')['jobs'];beforeq=read(V/'before'/Q.relative_to(R)/'state.json')['jobs']
 removed=[x for x in oldmodels if excluded(x)];assert len(removed)==25
 models=[dict(x,priority=1 if x['group'] in ['A','B','E'] else 2,include_in_paper=True) for x in oldmodels if not excluded(x)]
 removeids={x['run_id'] for x in removed};rows=[];controls=read(Q/'JOB_OVERRIDES.json') if (Q/'JOB_OVERRIDES.json').exists() else {};overrides=controls.setdefault('jobs',{})
 for m in removed:
  rid=m['run_id'];jid=effective(rid);s=q[jid];root=Path(m['run_root']);started=bool(s.get('launched') or s.get('started') or (root/'reports/stage_T0.json').exists() or ((root/'status.json').exists() and read(root/'status.json').get('global_step',0)>0))
  action='CONTINUE_EXCLUDED' if s['status']=='RUNNING' else 'ARCHIVE_COMPLETED' if s['status']=='COMPLETED' else 'CANCEL_UNSTARTED' if not started and s['status'] in ['WAITING','PENDING','CANCELLED'] else 'ARCHIVE_PARTIAL_NO_RETRY'
  rows.append({**m,'before_status':beforeq.get(jid,{}).get('status'),'revision_status':s['status'],'latest_status':s['status'],'actually_started':started,'action':action,'include_in_paper':False,'effective_queue_job_id':jid,'dependencies':json.dumps(read(B/'configs'/f'{rid}_job.json').get('dependencies',[])),'reason':'user ISBI v2 removes this setting at every seed'})
  if action=='CANCEL_UNSTARTED':
   for jpath in (Q/'jobs').glob(qid(rid)+'*.json'):
    j=read(jpath)
    if q.get(j['id'],{}).get('status') not in ['RUNNING','COMPLETED','FAILED','BLOCKED']:overrides[j['id']]={'cancelled':True,'reason':'ISBI v2 excluded unstarted comparison','revision':str(V)}
  else:overrides.setdefault(jid,{}).update(include_in_paper=False,reason=action)
 retained_jobs=[j for j in oldjobs if j['run_id'] not in removeids and not (j['kind']=='t0' and j['family']=='delayed')]
 # No retained direct/transitive dependency can point at an excluded logical model or delayed producer.
 cancelled_t0=[j for j in oldjobs if j['kind']=='t0' and j['family']=='delayed'];t0rows=[]
 for j in cancelled_t0:
  jid=effective(j['run_id']);assert q[jid]['status'] in ['WAITING','PENDING','CANCELLED'];assert not q[jid].get('launched')
  assert all(j['run_id'] not in z.get('dependencies',[]) for z in retained_jobs)
  for ident in [jid,qid(j['run_id'])+'_preflight']:overrides[ident]={'cancelled':True,'reason':'no retained consumers of delayed T0','revision':str(V)}
  t0rows.append({'run_id':j['run_id'],'action':'CANCEL_UNSTARTED','before_status':q[jid]['status'],'training_started':False,'reason':'zero retained consumers'})
 refs=[dict(x,include_in_paper=True) for x in oldrefs if not excluded(x)]
 ref=next(x for x in refs if x['family']=='four' and x['system']=='U' and x['method']=='mas')
 source27=Path(ref['reference_path']);cfg27=read(source27/'resolved_config.json');sourceplan27={'schema_version':1,'protocol':str(R/'data/benchmark_v0.2.0/protocol.json'),'run':cfg27['run'],'data':cfg27['data']};write(V/'mas_s2027_source_plan.json',sourceplan27)
 added=[];diffs=[]
 for lam,tag in [(0.5,'0p5'),(0.25,'0p25')]:
  key='mas_lambda_'+tag;refs.append({**ref,'method':key,'algorithm':'mas','lambda_mas':lam,'display_method':f'MAS (lambda={lam})','group':'MAS_STRENGTH'})
  for seed in [2027,2028,2029]:
   base=read(B/'configs'/f'isbi_four_U_mas_all_s{2028 if seed==2027 else seed}_job.json');sp=V/'mas_s2027_source_plan.json' if seed==2027 else Path(base['plan']);source=source27 if seed==2027 else B/'runs'/f'isbi_four_U_mas_all_s{seed}';plan=copy.deepcopy(read(sp));rid=f'isbi_four_U_{key}_all_s{seed}';sid=f'isbi_four_U_{key}_s{seed}';paths={n:B/'configs'/f'{rid}_{n}.json' for n in ['plan','method','freeze','job']}
   original=copy.deepcopy(plan);plan['run'].update(run_id=rid,output_dir=str(B/'runs'),release_freeze=str(paths['freeze']))
   for k in set(plan['run'])|set(original['run']):
    if k not in ['run_id','output_dir','release_freeze']:assert plan['run'].get(k)==original['run'].get(k),k
   assert all(plan['run'][k]==seed for k in ['model_init_seed','head_init_seed','base_data_order_seed'])
   method={'schema_version':1,'method':'mas','method_hyperparameters':{'lambda_mas':lam}}
   gpu=0 if seed==2028 else 1;uuid=read(B/'configs'/f'isbi_four_U_mas_all_s{2028 if gpu==0 else 2029}_job.json')['gpu_uuid']
   j={**base,'method':key,'algorithm':'mas','lambda_mas':lam,'display_method':f'MAS (lambda={lam})','seed':seed,'gpu':gpu,'gpu_uuid':uuid,'group':'MAS_STRENGTH','priority':1,'run_id':rid,'system_id':sid,'run_root':str(B/'runs'/rid),'plan':str(paths['plan']),'method_config':str(paths['method']),'dependencies':[],'state_mode':'same_method_complete','t0_source':str(source/'checkpoints/complete_T0.pt'),'t0_state_source':str(source/'checkpoints/complete_T0.pt'),'t0_source_plan':str(sp),'t0_acquisition':'reuse formal MAS full T0; no T0 updates or Omega estimation','expected_t0_hash':'8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59' if seed==2027 else base['expected_t0_hash'],'expected_new_updates':18120,'include_in_paper':True,'revision':str(V),'runtime_script':'runtime_mas_v2.py'}
   for k in ['t0_model_reference','t0_reference_plan','prior_state_mode','native_t0_adoption']:j.pop(k,None)
   for path,data in [(paths['plan'],plan),(paths['method'],method),(paths['job'],j)]:
    if path.exists():assert read(path)==data,('idempotency conflict',path)
    else:write(path,data)
   added.append(j);models.append(j)
   diffs.append({'run_id':rid,'reference_run_id':source.name,'reference_plan':str(sp),'scientific_differences':[{'field':'method_hyperparameters.lambda_mas','old':1.0,'new':lam}],'identity_differences':{k:{'old':original['run'].get(k),'new':plan['run'].get(k)} for k in ['run_id','output_dir','release_freeze']},'all_other_fields_equal':True,'new_updates':18120})
 retained_jobs+=added
 for j in retained_jobs:
  j['priority']=1 if j.get('group') in ['A','B','E','MAS_STRENGTH'] or j.get('family')=='four' or j['kind'].startswith('sfull') else 2
  if j['run_id'] not in {x['run_id'] for x in added}:
   ident=effective(j['run_id']);overrides.setdefault(ident,{}).update(priority=10000+j['priority']*100+(1 if j['kind'] in ['t0','sfull_t0'] else 5))
   if j['kind']=='t0':overrides.setdefault(qid(j['run_id'])+'_preflight',{}).update(priority=10000+j['priority']*100)
  assert not set(j.get('dependencies',[]))&removeids
  if j['kind'] in ['t0','sfull_t0']:t0rows.append({'run_id':j['run_id'],'action':'RETAIN','before_status':q.get(effective(j['run_id']),{}).get('status'),'consumers':';'.join(z['run_id'] for z in retained_jobs if j['run_id'] in z.get('dependencies',[]))})
 for ident in [PREFIX+'_finalize',PREFIX+'_finalize_increment']:
  assert q.get(ident,{}).get('status')!='RUNNING';overrides[ident]={'cancelled':True,'reason':'superseded by ISBI v2 finalization fence','revision':str(V)}
 assert len(models)==61 and len({m['system_id'] for m in models})==55
 assert len({(x['family'],x['method'],x['system']) for x in refs})==23
 with (Q/'registry.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  for name,data in [('models.json',models),('references.json',refs),('all_jobs.json',retained_jobs),('EXCLUDED_V2.json',rows),('HISTORICAL_REFERENCES_V2.json',[dict(x,include_in_paper=False) for x in oldrefs if excluded(x)])]:write(B/name,data)
  write(Q/'JOB_OVERRIDES.json',controls)
 write(V/'new_jobs.json',added);write(V/'CONFIG_DIFFS.json',diffs);write(V/'T0_DEPENDENCIES.json',t0rows);csvwrite(V/'EXCLUDED_TASKS.csv',rows);csvwrite(V/'T0_DEPENDENCIES.csv',t0rows)
 write(V/'applied.json',{'utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'stage':'MANIFEST_APPLIED_QUEUE_ACTIVATION_PENDING','target_systems':55,'target_models':61,'paper_rows':69,'settings':23,'added_runs':[j['run_id'] for j in added],'removed_comparisons':25,'dispositions':dict(__import__('collections').Counter(x['action'] for x in rows)),'new_T0_trainings':0})
 print(read(V/'applied.json'))
if __name__=='__main__':main()
