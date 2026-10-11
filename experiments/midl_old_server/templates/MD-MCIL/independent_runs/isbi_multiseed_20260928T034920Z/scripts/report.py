"""Read-only evidence aggregation. Missing seeds never count as complete."""

# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import csv,json,math,statistics,shutil,hashlib,zipfile,datetime,os,sys,fcntl
from pathlib import Path
from collections import defaultdict,Counter
from runtime import B,R,read,write,sha
Q=R/'independent_runs/coordination_20260919'
def csvout(path,rows,fields=None):
 fields=fields or list(dict.fromkeys(k for r in rows for k in r))
 with Path(path).open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows([{k:('NA' if v is None else v) for k,v in r.items()} for r in rows])
def mean(vals):return sum(vals)/len(vals) if vals and all(v is not None and math.isfinite(v) for v in vals) else None
def protocol(ref):
 root=Path(ref['reference_path']);cfg=read(root/'resolved_config.json')
 if ref['system']=='S-full':return read(read(cfg['plan'])['protocol'])
 if ref['method']=='joint':return read(read(cfg['original_plan'])['protocol'])
 return read(root/'run_manifest.json')['protocol_snapshot']
def copy_light(root,dest):
 names=['resolved_config.json','resolved_method.json','environment.json','gpu_identity.json','provenance.json','run_manifest.json','status.json','verification.json','t0_adoption.json','revision_T0_acceptance.json']
 files=[root/n for n in names if (root/n).is_file()]
 files += [p for folder in ['metrics','reports','resources'] for p in (root/folder).glob('*.json')]
 for p in files:
  q=dest/p.relative_to(root);q.parent.mkdir(parents=True,exist_ok=True)
  if not q.exists() or q.stat().st_size!=p.stat().st_size or q.stat().st_mtime_ns!=p.stat().st_mtime_ns:shutil.copy2(p,q)
 return files

def main(pack=False):
 refs=read(B/'references.json');models=read(B/'models.json');jobs=read(B/'all_jobs.json');qs=read(Q/'state.json');queue=qs['jobs'];prefix=B.name.replace('isbi_multiseed_','isbi_')
 runq={}
 existing_assets={r['server_path']:r for r in csv.DictReader((B/'SERVER_ASSET_INDEX.csv').open())} if (B/'SERVER_ASSET_INDEX.csv').exists() else {}
 jobmap={j['run_id']:j for j in jobs}
 for jid,state in queue.items():
  if jid.startswith(prefix):
   config=read(Q/'jobs'/f'{jid}.json');root=str(Path(config['completion_file']).parent)
   old=runq.get(root)
   if old is None or state.get('launched',state.get('started',0))>old[1].get('launched',old[1].get('started',0)) or jid>old[0]:runq[root]=(jid,state)
 def model_status(root,old=False):
  root=Path(root)
  if (B/'quarantine'/f'{root.name}.json').exists():return 'QUARANTINED'
  v=read(root/'verification.json') if (root/'verification.json').exists() else {};s=read(root/'status.json') if (root/'status.json').exists() else {}
  if s.get('status')=='COMPLETED' and (old or v.get('status')=='COMPLETED'):return 'REUSED' if old else 'COMPLETED'
  return runq.get(str(root),('',{}))[1].get('status',s.get('status','PENDING'))
 canonical=read(R/'data/benchmark_v0.1.1/protocol.json')['global_classes'];long=[];stage_rows=[];summaries=[];catalog=[];assets=[];validation=[];missing=[];hist=[];origin=[];labelmap=[]
 settings={}
 for ref in refs:settings.setdefault((ref['family'],ref['method'],ref['system']),[]).append(ref)
 assert len(settings)==33
 for key,rs in settings.items():
  family,method,system=key;p=protocol(rs[0]);stages=[s['name'] for s in p['stages']];final=stages[-1];labels=p['global_classes'];scope='shared5' if family=='shared5' else '18_classes'
  for i,name in enumerate(labels):labelmap.append({'family':family,'protocol_class_id':i,'global_class_id':canonical.index(name),'class_name':name,'global_id_namespace':'benchmark_v0.1.1'})
  allowed={name:[x['name'] for x in p['sources'] if any(name in st['supervised_classes_by_source'].get(x['name'],[]) for st in p['stages'])] for name in labels}
  for seed in [2027,2028,2029]:
   sid=f'isbi_{family}_{system.replace("-","")}_{method}_s{seed}';selected=[]
   for ref in rs:
    new=next((m for m in models if m['system_id']==sid and m['source']==ref['source']),None)
    root=Path(new['run_root'] if new else ref['reference_path']);old=new is None;state=model_status(root,old)
    selected.append((ref,root,old,state))
    paper=state!='QUARANTINED'
    catalog.append({**ref,'seed':seed,'run_id':root.name,'server_path':str(root),'status':state,'enters_paper':paper,'reference_run_id':ref['reference_run_id'],'queue_job_id':runq.get(str(root),('',{}))[0],'replacement_of':ref['reference_run_id'] if new and seed==2027 else '', 'system_id':sid,'actual_gpu':jobmap.get(root.name,{}).get('gpu',ref.get('historical_visible')),'gpu_uuid':jobmap.get(root.name,{}).get('gpu_uuid','historical_environment')})
    if new and seed==2027:hist.append({**ref,'enters_paper':False,'replacement_run_id':root.name})
    if root.exists():
     dest=B/'raw'/f'{family}_{system}_{method}_s{seed}'/root.name
     for sourcefile in copy_light(root,dest):origin.append({'relative_path':str((dest/sourcefile.relative_to(root)).relative_to(B)),'source':str(sourcefile)})
     for folder in ['checkpoints','predictions']:
      for a in (root/folder).glob('*'):
       if a.is_file() and a.suffix not in ['.partial']:
        assets.append({'server_path':str(a),'bytes':a.stat().st_size,'mtime_ns':a.stat().st_mtime_ns,'run_id':root.name,'purpose':folder,'fingerprint_status':'see immutable run provenance/stage report or T0_PROVENANCE','sha256':'','model_tensor_sha256':''})
   states=[s for _,_,_,s in selected];complete=all(s in ['COMPLETED','REUSED'] for s in states)
   state='REUSED' if complete and all(s=='REUSED' for s in states) else 'COMPLETED' if complete else 'BLOCKED' if any(s in ['BLOCKED','FAILED','QUARANTINED'] for s in states) else 'RUNNING' if 'RUNNING' in states else 'PENDING'
   values={};history={};stage_chain=True
   for stage in ([final] if method=='joint' else stages):
    cells={};raws=[];stage_ok=True;si=stages.index(stage);seen=[n for st in p['stages'][:si+1] for n in st['introduced_classes']]
    for ref,root,old,st in selected:
     if st=='QUARANTINED':stage_ok=False;continue
     label='matched' if method=='joint' and system=='U' else stage
     metric=root/'metrics'/f'test_{label}_per_class.json';summary=root/'metrics'/f'test_{label}_summary.json'
     if not metric.exists():stage_ok=False;continue
     rows=read(metric)
     if not isinstance(rows,list):missing.append(f'unsupported metric structure {metric}');stage_ok=False;continue
     ck=root/'checkpoints'/(('matched.pt' if method=='joint' else f'canonical_{stage}.pt') if system=='U' else f'deploy_{stage}.pt')
     for n,d in enumerate(rows):
      cname=d['class_name'];source=d['source'];cid=d['class_id'];assert labels[cid]==cname
      tau=next((st['name'] for st in p['stages'] if cname in st['supervised_classes_by_source'].get(source,[])),None)
      r={**d,'experiment_key':str(root.relative_to(R)),'run_id':root.name,'method':method,'variant':'strength_2' if family=='four' and method in ['ewc','si'] else 'original','protocol_family':family,'protocol_id':p['protocol_id'],'protocol_version':{'four':'benchmark_v0.2.0','three':'benchmark_v0.1.1','exposure':'benchmark_v0.3.0_exposure','delayed':'benchmark_v0.3.0_delayed','shared5':'shared5_three_stage'}[family],'unit':'fraction_0_1','source_file':str(metric),'source_row_0based':n,'metric_definition':'frozen per-source class AP/AUROC; disease-first source averaging','system':system,'training_label_scope':scope,'seed':seed,'system_result_id':sid,'stage':stage,'protocol_class_id':cid,'global_class_id':canonical.index(cname),'global_id_namespace':'benchmark_v0.1.1','output_exists':cname in seen,'source_supervision_open':tau is not None and stages.index(tau)<=si,'first_supervised_stage':tau,'checkpoint':str(ck),'evaluation_code':str(Path(ref['code'])/'src/remcil/evaluation'),'mask_provenance':str(root/'run_manifest.json') if system=='U' and method!='joint' else str(root/'resolved_config.json')}
      long.append(r);cells[cname,source]=r;raws.append(r)
    ap={};auc={}
    for cname in seen:
     needed=[cells.get((cname,s)) for s in allowed[cname]]
     if any(d is None for d in needed):stage_ok=False
     ap[cname]=mean([d.get('AP') if d and d.get('AP_defined',True) else None for d in needed]);auc[cname]=mean([d.get('AUROC') if d and d.get('AUROC_defined',True) else None for d in needed])
    mAP=mean(list(ap.values())) if stage_ok else None;AUROC=mean(list(auc.values())) if stage_ok else None;F=None
    oldnames=[n for n in seen if n not in p['stages'][si]['introduced_classes']]
    if method!='joint' and oldnames and stage_ok:
     fs=[]
     for n in oldnames:
      prior=[h[n] for h in history.values() if n in h and h[n] is not None]
      fs.append(max(prior)-ap[n] if prior and ap[n] is not None else None)
     F=mean(fs)
    if stage_ok:
     history[stage]=ap
     if system=='U':
      summaryfile=selected[0][1]/'metrics'/f'test_{"matched" if method=="joint" else stage}_summary.json'
      if summaryfile.exists():
       saved=read(summaryfile);err=abs(saved['cumulative_mauprc']-mAP) if mAP is not None else None
       ferr=abs(saved['average_forgetting']-F) if saved.get('average_forgetting') is not None and F is not None else None
       validation.append({'system_id':sid,'stage':stage,'mAP_absolute_error':err,'F_absolute_error':ferr,'status':'PASS' if err is not None and err<1e-12 and (ferr is None or ferr<1e-12) else 'FAIL'})
       # Retain frozen F exactly; reconstruction is checked separately.
       F=saved.get('average_forgetting') if method!='joint' else None
    else:stage_chain=False
    row={'protocol_family':family,'method':method,'system':system,'training_label_scope':scope,'seed':seed,'system_result_id':sid,'stage':stage,'mAP':mAP,'macro_AUROC':AUROC,'F':F,'F_NA_reason':'offline_joint' if method=='joint' else 'no_old_classes' if stage=='T0' else 'missing_stage_history' if F is None else '', 'stage_metrics_complete':stage_ok,'run_ids':';'.join(root.name for _,root,_,_ in selected),'unit':'fraction_0_1'}
    for source in [s['name'] for s in p['sources']]:row[f'{source}_mAP']=mean([d['AP'] for d in raws if d['source']==source and d.get('AP_defined',True)])
    stage_rows.append(row);values[stage]=row
   if complete and not stage_chain:state='PARTIAL';complete=False
   last=values[final];summaries.append({'protocol_family':family,'method':method,'variant':'strength_2' if family=='four' and method in ['ewc','si'] else 'original','system':system,'training_label_scope':scope,'seed':seed,'system_result_id':sid,'status':state,'mAP':last['mAP'] if complete else None,'macro_AUROC':last['macro_AUROC'] if complete else None,'F':last['F'] if complete else None,'actual_run_ids':';'.join(root.name for _,root,_,_ in selected),'T0_sources':';'.join((read(root/'t0_adoption.json').get('source',read(root/'t0_adoption.json').get('resume','')) if (root/'t0_adoption.json').exists() else str(root/'checkpoints/canonical_T0.pt')) for _,root,_,_ in selected) if method!='joint' else 'NA_offline_joint','unit':'fraction_0_1','complete_stage_chain':stage_chain})
   if not complete:missing.append(f'{sid}: {state}; models '+', '.join(f'{root.name}={s}' for _,root,_,s in selected))
 assert len(summaries)==99 and len({(r['protocol_family'],r['method'],r['system'],r['seed']) for r in summaries})==99
 seedrows=[]
 for key in settings:
  rows=[r for r in summaries if (r['protocol_family'],r['method'],r['system'])==key];complete=[r for r in rows if r['status'] in ['COMPLETED','REUSED']];row={'protocol_family':key[0],'method':key[1],'system':key[2],'valid_seeds':';'.join(str(r['seed']) for r in complete),'n':len(complete),'complete_three_seeds':len(complete)==3,'SD_definition':'sample standard deviation ddof=1','unit':'fraction_0_1'}
  for metric in ['mAP','macro_AUROC','F']:
   vs=[r[metric] for r in complete if r[metric] is not None];row.update({metric+'_mean':mean(vs),metric+'_SD':statistics.stdev(vs) if len(vs)>=2 else None,metric+'_n':len(vs),metric+'_valid_seeds':';'.join(str(r['seed']) for r in complete if r[metric] is not None)})
  seedrows.append(row)
 redundant=read(B/'REDUNDANT_RUNS.json') if (B/'REDUNDANT_RUNS.json').exists() else []
 for m in redundant:
  root=Path(m['run_root']);catalog.append({**m,'server_path':str(root),'status':model_status(root),'enters_paper':False,'queue_job_id':runq.get(str(root),('',{}))[0],'role':'redundant_pre_revision_run'})
  for sourcefile in copy_light(root,B/'raw/redundant'/root.name):origin.append({'relative_path':str((B/'raw/redundant'/root.name/sourcefile.relative_to(root)).relative_to(B)),'source':str(sourcefile)})
 out=B/'derived';csvout(out/'SOURCE_DISEASE_METRICS.csv',long);csvout(out/'STAGE_SUMMARY.csv',stage_rows);csvout(out/'RUN_SUMMARY.csv',summaries);csvout(out/'SEED_SUMMARY.csv',seedrows);csvout(out/'METRIC_RECONSTRUCTION_CHECKS.csv',validation);csvout(out/'LABEL_MAPPING.csv',list({tuple(r.values()):r for r in labelmap}.values()));csvout(B/'RUN_CATALOG.csv',catalog);csvout(B/'HISTORICAL_REPLACED_RUNS.csv',hist);write(B/'evidence/raw_origins.json',origin)
 audited=read(B/'evidence/t0_direct_audit.json')+read(B/'evidence/t0_state_audit.json')
 if (B/'evidence/REVISION_T0_AUDIT.json').exists():audited+=read(B/'evidence/REVISION_T0_AUDIT.json')['checks']
 bypath={r['checkpoint']:r for r in audited if r.get('checkpoint')}
 for a in assets:
  if a['server_path'] in bypath:
   t=bypath[a['server_path']];a['sha256']=t['checkpoint_sha256'];a['model_tensor_sha256']=t['model_tensor_sha256'];a['fingerprint_status']='direct checkpoint SHA-256 and normalized model tensors'
 sf_freeze=read(B/'S_FULL_FREEZE.json')
 for stream in (B/'configs').glob('*.json.gz'):
  assets.append({'server_path':str(stream),'bytes':stream.stat().st_size,'mtime_ns':stream.stat().st_mtime_ns,'run_id':'shared_source_stream','purpose':'frozen_seed_derived_S_full_sample_stream','fingerprint_status':'frozen generated file SHA-256','sha256':sf_freeze['files'][str(stream)],'model_tensor_sha256':'','fingerprint_source':str(B/'S_FULL_FREEZE.json')})
 for a in assets:
  old=existing_assets.get(a['server_path'])
  if old and str(old['bytes'])==str(a['bytes']) and str(old['mtime_ns'])==str(a['mtime_ns']):
   for k in ['sha256','model_tensor_sha256','method_state_semantic_sha256','fingerprint_status','fingerprint_source']:
    if old.get(k):a[k]=old[k]
 csvout(B/'SERVER_ASSET_INDEX.csv',assets)
 t0=[]
 for row in audited:
  t0.append({**row,'origin':'historical audit','method_state_note':'state semantic hash differs from container byte hash; see t0_state_audit for online-state recovery'})
 for j in jobs:
  if j['kind'] in ['t0','sfull_t0']:
   root=B/'runs'/j['run_id'];t0.append({'run_id':j['run_id'],'origin':'new common T0','checkpoint':str(root/'checkpoints/complete_T0.pt'),'status':model_status(root),'gpu':j['gpu'],'gpu_uuid':j['gpu_uuid'],'planned_updates':j['expected_updates'][0]})
 for j in jobs:
  root=B/'runs'/j['run_id'];ad=root/'t0_adoption.json';rp=root/('resources/T0.json' if j['kind'].startswith('sfull') else 'reports/stage_T0.json')
  if ad.exists() or rp.exists():
   a=read(ad) if ad.exists() else {};r=read(rp) if rp.exists() else {};t0.append({'run_id':j['run_id'],'origin':'runtime adoption and actual stage report','model_tensor_sha256':r.get('canonical_model_state_sha256',r.get('model_sha256',a.get('model_tensor_sha256',a.get('actual_model_state_sha256')))),'model_source':a.get('source',a.get('resume',str(root/'checkpoints/complete_T0.pt'))),'method_state_source':a.get('state_source',a.get('source',a.get('resume'))),'state_mode':a.get('state_mode',j.get('state_mode')),'gpu':j['gpu'],'gpu_uuid':j['gpu_uuid'],'adoption_evidence':str(ad) if ad.exists() else None,'stage_report':str(rp) if rp.exists() else None})
 csvout(B/'T0_PROVENANCE.csv',[{k:json.dumps(v) if isinstance(v,(dict,list)) else v for k,v in r.items()} for r in t0]);write(B/'T0_PROVENANCE.json',t0)
 targetids={r['system_id'] for r in models};target=[s for s in summaries if s['system_result_id'] in targetids];mc=Counter(model_status(m['run_root']) for m in models);sc=Counter(s['status'] for s in target)
 groups={}
 for priority in [1,2,3]:
  ids={m['system_id'] for m in models if m['priority']==priority};groups[f'P{priority}']={'target_systems':len(ids),'statuses':dict(Counter(s['status'] for s in target if s['system_result_id'] in ids))}
 t0jobs=[j for j in jobs if j['kind'] in ['t0','sfull_t0']];t0count=Counter(model_status(B/'runs'/j['run_id']) for j in t0jobs)
 done=not any((B/'quarantine').glob('*.json')) and all(r['complete_three_seeds'] for r in seedrows) and all(v['status']=='PASS' for v in validation)
 completion={'status':'COMPLETED' if done else 'IN_PROGRESS','generated_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'target_systems':74,'target_model_sequences':80,'system_status_counts':dict(sc),'model_status_counts':dict(mc),'priorities':groups,'common_T0_dependency_status_counts':dict(t0count),'planned_common_T0_trainings':len(t0jobs),'planned_total_actual_T0_trainings':len(t0jobs)+4+sum(j.get('t0_acquisition','').startswith('natural') for j in jobs),'planned_distinct_loss_T0_trainings':4,'planned_natural_BCE_T0_trainings':sum(j.get('t0_acquisition','').startswith('natural') for j in jobs),'E_2027_systems':{s['system_result_id']:s['status'] for s in target if s['seed']==2027},'three_seed_settings_complete':sum(r['complete_three_seeds'] for r in seedrows),'total_settings':33,'single_seed_summary_rows':99,'all_requested_tables_figures_have_three_seeds':done,'queue_state':str(Q/'state.json'),'not_completion_evidence':'enqueued jobs, zero exit codes without fixed-budget checkpoints, partial stage metrics','state_recovery_T0_replays':0}
 for m in models:
  m['status']=model_status(m['run_root']);m['effective_queue_job_id']=runq.get(m['run_root'],('',{}))[0]
  if m['run_id'] in jobmap:m['gpu']=jobmap[m['run_id']]['gpu'];m['gpu_uuid']=jobmap[m['run_id']]['gpu_uuid']
 csvout(B/'TARGET_MODELS.csv',models)
 systems=read(B/'models.json');systemrows=[]
 for row in target:
  ms=[m for m in models if m['system_id']==row['system_result_id']];systemrows.append({**row,'group':ms[0]['group'],'priority':ms[0]['priority'],'model_count':len(ms)})
 csvout(B/'TARGET_SYSTEMS.csv',systemrows)
 replacements=list(csv.DictReader((B/'REPLACEMENT_MAP.csv').open()))
 for row in replacements:row['status']=model_status(B/'runs'/row['replacement_run_id'])
 csvout(B/'REPLACEMENT_MAP.csv',replacements)
 started_T0=[];completed_T0=[]
 for j in jobs:
  if j['kind'] in ['t0','sfull_t0'] or (j['kind']=='cil' and not j.get('t0_source') and not j.get('native_t0_adoption')) or (j['kind']=='sfull' and j.get('t0_acquisition','').startswith('natural')):
   root=B/'runs'/j['run_id'];st=read(root/'status.json') if (root/'status.json').exists() else {}
   if st.get('global_step',st.get('cursor',0))>0 or (root/'reports/stage_T0.json').exists() or (root/'resources/T0.json').exists():started_T0.append(j['run_id'])
   if (root/'reports/stage_T0.json').exists() or (root/'resources/T0.json').exists():completed_T0.append(j['run_id'])
 completion.update(new_model_sequences_planned=80,redundant_model_sequences=len(redundant),redundant_model_status_counts=dict(Counter(model_status(m['run_root']) for m in redundant)),reused_target_model_sequences=mc.get('REUSED',0),unchanged_2027_systems_reused=sum(r['seed']==2027 and r['status']=='REUSED' for r in summaries),T0_trainings_with_recorded_updates=len(started_T0),T0_trainings_with_recorded_updates_ids=started_T0,T0_trainings_completed=len(completed_T0),asset_index_status='see SERVER_ASSET_INDEX.csv fingerprint_status; progress snapshot may defer non-T0 fingerprint refresh to finalizer')
 write(B/'completion.json',completion);write(B/'evidence/queue_snapshot.json',qs)
 (B/'MISSING_OR_BLOCKED.md').write_text('# Missing or unfinished\n\n'+'\n'.join('- '+s for s in missing)+'\n\nNo missing seed is imputed. E replacements are unconditional; replaced 2027 runs are excluded from primary tables.\n')
 failures=[v for v in validation if v['status']!='PASS']
 (B/'VALIDATION_REPORT.md').write_text('# Validation\n\n74 target systems / 80 required model sequences (one pre-revision redundant CXR run retained); 33 settings × 3 seeds = 99 summary identities verified.\n\n'+f'{len(validation)} available U stage metrics reconstructed; failures: {len(failures)}. Sample SD uses ddof=1 after per-seed disease/source aggregation. Joint F stays NA; negative CIL F preserved.\n\n'+'Existing direct T0 tensor checks, state checks and two-update side-recording/GPU checks are in evidence/ and preflight/. Runtime verifies GPU UUID, T0 weight identity, source configuration and fixed update budgets. Checks for future checkpoints are NOT YET DUE, not passed.\n\n'+'Historical three/four T0 Parquet bytes differ; effective ordered cases/pixels/masks match. The raw mask differences occur only on excluded images. Ordinary three-stage code and evaluator remain historical. Old runs are never overwritten.\n\n'+f'Current completion: {json.dumps(completion,ensure_ascii=False)}\n')
 (B/'README.md').write_text('# ISBI multiseed execution and evidence\n\nRead completion.json → MISSING_OR_BLOCKED.md → derived/RUN_SUMMARY.csv → derived/SEED_SUMMARY.csv. This is a live execution bundle until completion.status is COMPLETED.\n\nScope: user-authorized A–E only, seeds 2028/2029 plus 8 replacement 2027 model sequences (8 systems). 74 target systems, 80 required sequences; one completed pre-revision CXR rerun retained as redundant; 12 common T0 dependencies, 4 distinct-loss T0s inside RebLL/RLDAM sequences, and 29 unstarted BCE/source sequences changed to original-method natural T0 by the user increment; these T0s do not add scientific comparison items. No CR/RB/SF-MAS/STQR component or strength search. 2027 old references are retained.\n\nThe only GPU scheduler is ../coordination_20260919; queue/*.json records exact commands/dependencies and immutable retry IDs. All new-seed GPU work is bound by UUID, seed 2028 to physical GPU0 and 2029 to GPU1. E U and Shared5 use GPU1; E S-full uses original CXR FT on GPU1 plus new CT FT on GPU0. Original 2027 Joint GPU0 and historical CT/U cross-card comparisons remain declared exceptions. See PAPER_SELECTION.json and revisions/20260928_increment/.\n\nTwo-update preflight proves capture does not change model or global RNG for each new seed. Actual T0 SI path and encounter-time DER++ logits are recorded. Existing three-stage 2027 online state was audited under the prior revision; the latest user increment now assigns unstarted 2027 FT/ER/DER++/RCLP to natural T0, while the running A-GEM is retained. No deterministic replay dependency is added.\n\nRaw AP/AUROC/mAP/F are fractions (0–1 for AP/AUROC; F may be negative). Display percentages ×100 and F percentage points ×100. Class-first source means are computed before seed means/SD. Joint F is NA. Shared5 IDs map to benchmark_v0.1.1 global concept IDs, and protocol-local IDs are retained for every protocol. Delayed output existence and legal supervision are separate columns. No mAP-first, delta, gamma, bootstrap or plots are added.\n\nRefresh: `CUDA_VISIBLE_DEVICES=\"\" '+str(R/'environment/venv/bin/python')+' '+str(B/'scripts/report.py')+' --pack`. Check and resume commands are in HANDOFF.md. Do not submit another GPU controller.\n')
 (out/'METRIC_FIELDS.md').write_text('AP/AUROC/positive/negative/defined fields preserve frozen per-class semantics. class_id and protocol_class_id are local to the original protocol; global_class_id is name-mapped to benchmark_v0.1.1. Required sources are taken from all legal supervision declarations, as the frozen evaluator does; source_supervision_open separately indicates whether that source had received supervision by this stage. Missing required sources make the macro undefined. F = mean over old classes of maximum defined prior class AP minus current class AP (current stage excluded from maximum); frozen saved U F remains authoritative. No pooled-source AP or equal weighting of all 23 cells.\n')
 if pack:package()
 print(json.dumps(completion,indent=2))

def package():
 # Exclude large checkpoints/predictions, compressed historical archives and live logs.
 excluded={'runs','preflight'};files=[]
 for p in B.rglob('*'):
  if not p.is_file() or p.name in ['MANIFEST.json','ZIP_VALIDATION.json'] or p.suffix in ['.zip','.pt','.parquet','.gz','.pyc','.partial'] or '__pycache__' in p.parts:continue
  rel=p.relative_to(B)
  if rel.parts[0]=='runs':continue
  if p.stat().st_size>20*1024*1024:continue
  files.append(p)
 origins={r['relative_path']:r['source'] for r in read(B/'evidence/raw_origins.json')}
 if (B/'evidence/REFERENCE_FILES.json').exists():origins.update({r['relative_path']:r['source'] for r in read(B/'evidence/REFERENCE_FILES.json')})
 manifest=[{'relative_path':str(p.relative_to(B)),'source':origins.get(str(p.relative_to(B)),str(p)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(files)]
 write(B/'MANIFEST.json',{'self_excluded':True,'files':manifest})
 out=B.parent/(B.name+'_evidence.zip');tmp=out.with_suffix('.partial')
 with zipfile.ZipFile(tmp,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for p in sorted(files)+[B/'MANIFEST.json']:z.write(p,str(p.relative_to(B)))
 os.replace(tmp,out)
 with zipfile.ZipFile(out) as z:
  assert z.testzip() is None
  # Read/decompress every manifest member and check its bytes against manifest.
  for row in manifest:assert hashlib.sha256(z.read(row['relative_path'])).hexdigest()==row['sha256']
  import tempfile
  with tempfile.TemporaryDirectory(prefix='isbi_zip_verify_',dir='/tmp') as temp:
   z.extractall(temp)
   for row in manifest:assert sha(Path(temp)/row['relative_path'])==row['sha256']
 v={'zip':str(out),'bytes':out.stat().st_size,'sha256':sha(out),'members':len(files)+1,'CRC':'PASS','all_members_decompressed_and_manifest_verified':True,'actual_extract_to_temporary_directory':'PASS','completion_status':read(B/'completion.json')['status']};write(B/'ZIP_VALIDATION.json',v);write(out.with_suffix('.zip.validation.json'),v);out.with_suffix('.zip.sha256').write_text(v['sha256']+'  '+out.name+'\n')
if __name__=='__main__':
 with (B/'report.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);main('--pack' in sys.argv)
