"""Only new-slot metrics, inherited E metrics, and frozen selection-pair consequences."""
import csv,time,copy,statistics,collections
import numpy as np
from locations import *
from core import study_max,cluster_weights,percentile_ci,metric_row,canonical_digest
from vectorized import bootstrap_metrics,paired_auc_did
from evaluation import evaluate_arrays,three_seed_summary

def csv_write(name,rows):
 def flatten(row,prefix=''):
  out={}
  for k,v in row.items():
   if isinstance(v,dict):out.update(flatten(v,prefix+k+'_'))
   elif isinstance(v,list):out[prefix+k]=json.dumps(v,ensure_ascii=False)
   else:out[prefix+k]=v
  return out
 flat=[flatten(q) for q in rows]
 if not flat:return
 with (R/'outputs'/f'{name}.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for q in flat for k in q)));w.writeheader();w.writerows(flat)

def main():
 start=time.monotonic();cpu=time.process_time();freeze=read(R/'freeze.json')
 for p,h in freeze['files'].items():assert sha(R/p)==h,p
 plan=read(R/'evaluation_plan.json');slots=read(R/'private/model_slots.json');studies=sorted([s for s in read(E/'private/studies.json') if s['eligible']],key=lambda s:s['study']);order=read(E/'private/input_order.json');selection=read(R/'selection_mapping.json')['selections'];needed={(q['key'],q['seed']) for q in selection};newset={(s['key'],s['seed']) for s in slots};pred={};checks=[];cost=[];cache={}
 def aggregate(path,h):
  assert sha(path)==h
  if path not in cache:
   image=np.load(path,allow_pickle=False);ids,pats,sp=study_max(image,order['studies'],order['patients']);assert ids==[s['study'] for s in studies]
   ref=np.full_like(sp,-np.inf);lookup={s:i for i,s in enumerate(ids)}
   for i,s in enumerate(order['studies']):ref[lookup[s]]=np.maximum(ref[lookup[s]],image[i])
   assert np.array_equal(sp,ref);checks.append({'prediction_sha256':h,'rows':len(sp),'independent_max_abs':0.0});cache[path]=sp
  return cache[path]
 for slot in slots:
  rec=read(R/'queue'/(slot['slot_id'].replace(':','_')+'.json'));assert rec['status']=='COMPLETE' and rec['freeze_sha256']==sha(R/'freeze.json');pred[slot['slot_id']]=aggregate(rec['prediction_path'],rec['prediction_sha256']);cost.append({k:rec.get(k) for k in ['slot_id','origin','model_hash','batch_forward_calls','seconds','training_updates','E_alias']})
 for s in read(E/'private/model_slots.json'):
  if (s['key'],s['seed']) not in needed:continue
  rec=read(E/'queue/slots'/(s['slot_id'].replace(':','_')+'.json'));g=read(E/f'queue/{rec["task_id"]}.json');assert g['model_hash']==s['model_tensor_sha256'] and g['freeze_sha256']==sha(E/'inference_freeze.json');pred[s['slot_id']]=aggregate(str(E/f'private/predictions/{rec["task_id"]}.npy'),rec['prediction_sha256'])
 local_plan=copy.deepcopy(plan);local_plan['scope']['seeds']=[]
 result=evaluate_arrays(slots,studies,pred,read(R/'thresholds.json'),local_plan)
 for name in ['paired_contrasts','Joint_shared_old_threshold','contrast_three_seed']:result.pop(name,None)
 for name in ['operating_points','negative_flips']:
  for row in result[name]:
   if row['class_id'] not in [1,10]:row.update(status='OUT_OF_SCOPE',reason='Only CM/PE workpoints authorized; no additional threshold generation')
 old=read(E/'outputs/results.json')
 inherited={name:[dict(q,provenance='E_INHERITED') for q in old[name] if (q.get('key'),q.get('seed')) in needed] for name in ['stage_metrics','retention','operating_points','negative_flips']}
 for name in inherited:
  for q in result[name]:q['provenance']='X_SUPPLEMENT'
  csv_write('new_'+name,result[name]);csv_write('selected_'+name,result[name]+inherited[name])
 csv_write('new_ECE_bins',result['ECE_bins'])
 metricidx={(q['key'],q['seed'],q['stage'],q['class_name']):q for q in result['stage_metrics']+inherited['stage_metrics']};retidx={(q['key'],q['seed'],q['class_name'],q['metric']):q for q in result['retention']+inherited['retention']}
 dw,pop=cluster_weights([s['patient'] for s in studies],1000,314159);pw,pop2=cluster_weights([s['patient'] for s in studies],10000,271828);assert np.array_equal(pop,pop2);assert canonical_digest(pop.tolist())==old['bootstrap_identity']['patient_order_sha256'];drawcache={};primary=[];selected={}
 for q in selection:
  key=q['key'];seed=q['seed'];row={**q,'source':'CXR','subset':'test','unit':'Study_max_frontal','provenance':'X_SUPPLEMENT' if (key,seed) in newset else 'E_INHERITED','external_status':'AVAILABLE'};aps=[metricidx[key,seed,'T3',c['name']]['AP'] for c in plan['classes']];row['CXR_five_class_macro_AP']=float(np.mean(aps)) if None not in aps else None
  for name,abbr in [('Cardiomegaly','CM'),('Pleural Effusion','PE')]:
   rr=retidx[key,seed,name,'AUROC'];row[abbr+'_first_AUROC']=rr['first'];row[abbr+'_final_AUROC']=rr['final'];row[abbr+'_retention_change']=rr['change']
  row['CXR_two_disease_worst_AUROC_loss']=max(-row['CM_retention_change'],-row['PE_retention_change']);primary.append(row);selected[seed,q['criterion']]=row
 def draws(key,seed):
  if (key,seed) in drawcache:return drawcache[key,seed]
  aps=[];loss=[]
  for j,c in enumerate(plan['classes']):
   m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[m];p=pred[f'{key}:{seed}:T3'][m,c['global_class_id']];bs=bootstrap_metrics(y,p,dw[:,m]);aps.append(bs['AP'])
   if c['global_class_id'] in [1,10]:
    p0=pred[f'{key}:{seed}:{c["first_legal_stage"]}'][m,c['global_class_id']];loss.append(bootstrap_metrics(y,p0,dw[:,m])['AUROC']-bs['AUROC'])
  ans={'macro_AP':np.mean(aps,axis=0),'loss':np.max(loss,axis=0)};drawcache[key,seed]=ans;return ans
 costs=[];paired=[];independent=[]
 for seed in [2027,2028,2029]:
  a=selected[seed,'max_mAP'];b=selected[seed,'constrained'];da=draws(a['key'],seed);db=draws(b['key'],seed)
  costs.append({'seed':seed,'pool':20,'max_mAP_key':a['key'],'constrained_key':b['key'],'capability_cost':a['CXR_five_class_macro_AP']-b['CXR_five_class_macro_AP'],'cost_CI':percentile_ci(da['macro_AP']-db['macro_AP'],1000),'CXR_retention_benefit':a['CXR_two_disease_worst_AUROC_loss']-b['CXR_two_disease_worst_AUROC_loss'],'benefit_CI':percentile_ci(da['loss']-db['loss'],1000),'role':'descriptive','repetitions':1000,'patients':500})
  for j,c in enumerate(plan['classes']):
   if c['global_class_id'] not in [1,10]:continue
   m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[m];cid=c['global_class_id'];tau=c['first_legal_stage'];arrays=[pred[f'{k}:{seed}:{st}'][m,cid] for k in [b['key'],a['key']] for st in [tau,'T3']];val,_=paired_auc_did(y,*arrays,pw[:,m]);row={'seed':seed,'class_name':c['name'],'constrained_key':b['key'],'max_mAP_key':a['key'],'contrast':'constrained retention change minus max_mAP retention change','role':'descriptive supplemental; not E MAS primary','valid_studies':len(y),'positive':int(y.sum()),'negative':int(len(y)-y.sum()),'patients':500,'repetitions':10000,**val};paired.append(row)
   def auc(p):
    z=p[y==1,None]-p[y==0][None,:];return float(np.mean((z>0)+.5*(z==0)))
   ref=auc(arrays[1])-auc(arrays[0])-auc(arrays[3])+auc(arrays[2]);assert abs(ref-row['estimate'])<1e-14;independent.append({'seed':seed,'class_name':c['name'],'independent_pairwise_estimate':ref,'abs_error':abs(ref-row['estimate'])})
 flips=result['negative_flips']+inherited['negative_flips'];flipcheck=[]
 for row in flips:
  if row['class_id'] not in [1,10] or row.get('status')!='AVAILABLE':continue
  cid=row['class_id'];j=next(i for i,c in enumerate(plan['classes']) if c['global_class_id']==cid);m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[m];a=pred[f'{row["key"]}:{row["seed"]}:{row["first_stage"]}'][m,cid]>=row['threshold'];b=pred[f'{row["key"]}:{row["seed"]}:T3'][m,cid]>=row['threshold'];counts={(i,k):sum(int(yy==1 and aa==i and bb==k) for yy,aa,bb in zip(y,a,b)) for i in [0,1] for k in [0,1]};st=row['study_counts'];assert all(counts[i,k]==st[f'old_{i}_new_{k}'] for i,k in counts);assert sum(counts.values())==int(y.sum());assert abs(st['sensitivity_change']-(counts[0,1]-counts[1,0])/y.sum())<1e-14
  flipcheck.append({'key':row['key'],'seed':row['seed'],'class_name':row['class_name'],'point':row['point'],'positive':int(y.sum()),'four_cells_and_sensitivity_identity':'PASS'})
 summaries={'selection_three_seed':three_seed_summary(primary,['CXR_five_class_macro_AP','CM_first_AUROC','CM_final_AUROC','CM_retention_change','PE_first_AUROC','PE_final_AUROC','PE_retention_change','CXR_two_disease_worst_AUROC_loss'],['criterion']),'cost_three_seed':three_seed_summary(costs,['capability_cost','CXR_retention_benefit'],['pool']),'paired_three_seed':three_seed_summary(paired,['estimate'],['class_name'])};summary_checks=[]
 for name,rs in summaries.items():
  source=primary if name=='selection_three_seed' else costs if name=='cost_three_seed' else paired;group='criterion' if name=='selection_three_seed' else 'pool' if name=='cost_three_seed' else 'class_name'
  for row in rs:
   group_rows=[q for q in source if q[group]==row[group]];assert len(group_rows)==3
   for field,value in row.items():
    if not isinstance(value,dict):continue
    vv=[q[field] for q in group_rows];assert abs(statistics.mean(vv)-value['mean'])<1e-14 and abs(statistics.stdev(vv)-value['sample_SD'])<1e-14;summary_checks.append({'table':name,'group':str(row[group]),'metric':field,'mean_and_ddof1_SD':'PASS'})
 # Mechanical supplementation of already frozen auxiliary mappings; no additional inference.
 allmap=read(E/'outputs/selection_results.json')['all_frozen_mappings'];pidx={(q['key'],q['seed']):q for q in primary};updated=[]
 for oldrow in allmap:
  r=dict(oldrow)
  if r.get('external_status')=='OUT_OF_PREPARED_MATRIX' and (r.get('key'),r['seed']) in pidx:
   q=pidx[r['key'],r['seed']]
   for f,v in q.items():
    if f.startswith(('CXR_','CM_','PE_')):r[f]=v
   r.update(external_status='AVAILABLE',supplement_origin='X_FIXED_PRIMARY_WINNER_SLOTS')
  updated.append(r)
 # Original 14 pool and MAS comparisons preserved byte-for-byte separately.
 import shutil
 for name in ['paired_contrasts.csv','contrast_three_seed.csv','selection_cost.csv','selection_cost_three_seed.csv']:shutil.copyfile(E/'outputs'/name,R/'outputs'/('inherited_E_'+name))
 for name,rows in {'main_selection_external':primary,'selection_cost':costs,'winner_retention_contrasts':paired,'all_frozen_rules_updated':updated,'inference_cost':cost,'aggregation_verification':checks,'negative_flip_verification':flipcheck,'paired_point_verification':independent,'summary_verification':summary_checks,**summaries}.items():csv_write(name,rows)
 write('outputs/results.json',{'new_slot_metrics':result,'primary_selections':primary,'selection_cost':costs,'winner_retention_contrasts':paired,**summaries,'bootstrap_identity':{'patient_order_sha256':canonical_digest(pop.tolist()),'paired_weights_sha256':canonical_digest(pw.tolist()),'descriptive_weights_sha256':canonical_digest(dw.tolist()),'patients':len(pop),'Studies':len(studies),'seed':271828,'descriptive_seed':314159}})
 write('evidence/statistics_acceptance.json',{'status':'PASS','utc':utc(),'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'new_slots':len(slots),'new_stage_rows_including_NA':len(result['stage_metrics']),'main_mappings':len(primary),'main_mappings_available':sum(q['external_status']=='AVAILABLE' for q in primary),'paired_checks':len(independent),'flip_checks':len(flipcheck),'summary_checks':len(summary_checks),'aggregation_checks':len(checks),'remaining_matrix_outside_auxiliary_rows':sum(q['external_status']=='OUT_OF_PREPARED_MATRIX' for q in updated),'training_updates':0})
 print('STATISTICS_PASS',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
