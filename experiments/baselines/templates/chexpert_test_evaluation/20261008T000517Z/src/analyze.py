"""Fixed analysis; consumes verified finite-matrix predictions only."""
import csv,collections,time,hashlib,json
import numpy as np
from runtime import *
from core import study_max,metric_row,fixed_threshold_pair,cluster_weights,percentile_ci,canonical_digest
from vectorized import bootstrap_metrics
from evaluation import evaluate_arrays,three_seed_summary

def csv_write(name,rows):
 if not rows:write('outputs/'+name+'.json',[]);return
 flat=[]
 def flatten(d,prefix=''):
  out={}
  for k,v in d.items():
   key=prefix+k
   if isinstance(v,dict):out.update(flatten(v,key+'_'))
   elif isinstance(v,list):out[key]=json.dumps(v,ensure_ascii=False)
   else:out[key]=v
  return out
 for row in rows:flat.append(flatten(row))
 keys=list(dict.fromkeys(k for row in flat for k in row));path=R/'outputs'/f'{name}.csv'
 with path.open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=keys);writer.writeheader();writer.writerows(flat)

def main():
 start=time.monotonic();cpu=time.process_time();plan=read(R/'evaluation_plan.json');tasks=read(R/'queue/tasks.json');slots=read(R/'private/model_slots.json');records=sorted(read(R/'private/eligible_frontal.json'),key=lambda q:q['image_id']);studies=sorted([q for q in read(R/'private/studies.json') if q['eligible']],key=lambda q:q['study']);pred={};cost=[];checks=[]
 order=read(R/'private/input_order.json');assert [q['image_id'] for q in records]==order['image_ids'];expected_order=[q['study'] for q in studies]
 for task in tasks:
  row=read(R/f'queue/{task["task_id"]}.json');f=R/f'private/predictions/{task["task_id"]}.npy'
  assert row['status']=='COMPLETE' and row['freeze_sha256']==sha(R/'inference_freeze.json') and sha(f)==row['prediction_sha256']
  image=np.load(f,allow_pickle=False);ids,pats,sp=study_max(image,order['studies'],order['patients']);assert ids==expected_order
  # Independent scatter-max implementation; never reuse study_max for verification.
  ref=np.full_like(sp,-np.inf);lookup={s:i for i,s in enumerate(expected_order)}
  for i,s in enumerate(order['studies']):ref[lookup[s]]=np.maximum(ref[lookup[s]],image[i])
  assert np.array_equal(ref,sp)
  for sid in task['slots']:
   done=read(R/'queue/slots'/ (sid.replace(':','_')+'.json'));assert done['prediction_sha256']==row['prediction_sha256'];pred[sid]=sp
  cost.append({k:row[k] for k in ['task_id','model_hash','seconds','batch_forward_calls','unique_dataset_forward_passes','training_updates']}|{'logical_slots':len(task['slots']),'GPU_index':row['device']['index'],'GPU_uuid':row['device']['uuid']})
  checks.append({'task_id':task['task_id'],'logical_slots':len(task['slots']),'image_rows':len(image),'study_rows':len(sp),'independent_aggregation_max_abs':float(np.max(np.abs(ref-sp))),'prediction_sha256':row['prediction_sha256']})
 assert len(pred)==len(slots)==111
 thresholds=list(csv.DictReader(open(R/'private/inherited/B/outputs/B_internal_study_thresholds.csv')))
 result=evaluate_arrays(slots,studies,pred,thresholds,plan)
 # Independently verify every negative-flip count and signed identity from study arrays.
 flip_checks=[]
 for row in result['negative_flips']:
  if row.get('status')!='AVAILABLE':continue
  cid=row['class_id'];j=next(i for i,c in enumerate(plan['classes']) if c['global_class_id']==cid);mask=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[mask]
  a=pred[f'{row["key"]}:{row["seed"]}:{row["first_stage"]}'][mask,cid]>=row['threshold'];b=pred[f'{row["key"]}:{row["seed"]}:T3'][mask,cid]>=row['threshold'];counts={(i,k):sum(int(yy==1 and aa==i and bb==k) for yy,aa,bb in zip(y,a,b)) for i in [0,1] for k in [0,1]};st=row['study_counts'];den=sum(counts.values())
  assert all(counts[i,k]==st[f'old_{i}_new_{k}'] for i,k in counts)
  assert den==int(y.sum()) and abs(st['sensitivity_change']-(counts[0,1]-counts[1,0])/den)<1e-14
  flip_checks.append({'key':row['key'],'seed':row['seed'],'class_name':row['class_name'],'point':row['point'],'positive_Study_denominator':den,'four_cells_sum_pass':True,'sensitivity_gain_minus_loss_pass':True})
 # Independently recompute CM paired point AUROC using positive-negative rank comparisons.
 independent_primary=[]
 for row in result['paired_contrasts']:
  if row.get('metric')!='AUROC' or row.get('estimate') is None:continue
  c=next(c for c in plan['classes'] if c['name']==row['class_name']);j=plan['classes'].index(c);cid=c['global_class_id'];m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[m]
  def auc(key,stage):
   p=pred[f'{key}:{row["seed"]}:{stage}'][m,cid];diff=p[y==1,None]-p[y==0][None,:];return float(np.mean((diff>0)+.5*(diff==0)))
  value=(auc(row['key'],'T3')-auc(row['key'],c['first_legal_stage']))-(auc('mas','T3')-auc('mas',c['first_legal_stage']))
  assert abs(value-row['estimate'])<1e-14;independent_primary.append({'key':row['key'],'seed':row['seed'],'class_name':row['class_name'],'independent_pairwise_auc_did':value,'reported':row['estimate'],'abs_error':abs(value-row['estimate'])})
 for name,rows in result.items():
  if isinstance(rows,list):csv_write(name,rows)
 write('outputs/results.json',result)
 csv_write('inference_cost',cost);csv_write('aggregation_verification',checks);csv_write('negative_flip_verification',flip_checks);csv_write('paired_point_verification',independent_primary)
 # Reuse frozen internal dev mapping. OUT_OF_PREPARED_MATRIX is never substituted.
 metric_index={(q['key'],q['seed'],q['stage'],q['class_name']):q for q in result['stage_metrics']};ret_index={(q['key'],q['seed'],q['class_name'],q['metric']):q for q in result['retention']}
 selection=[];selprimary={};known={(s['key'],s['seed']) for s in slots}
 for pool in [14,20]:
  lock=read(R/f'private/pool{pool}_selection_lock.json')
  for q in lock['selections']:
   out={k:q[k] for k in ['seed','criterion','epsilon','key','status'] if k in q};out.update(pool=pool,selection_source_sha256=sha(R/f'private/pool{pool}_selection_lock.json'),selection_frozen_utc=lock['utc'],source='CXR',subset='test',unit='Study_max_frontal')
   if q.get('key') is None or q['status']!='SELECTED':out['external_status']='NO_SELECTION'
   elif (q['key'],q['seed']) not in known:out['external_status']='OUT_OF_PREPARED_MATRIX'
   else:
    out['external_status']='AVAILABLE';stage='Joint' if q['key']=='joint' else 'T3';m=[metric_index[q['key'],q['seed'],stage,c['name']]['AP'] for c in plan['classes']];out['CXR_five_class_macro_AP']=float(np.mean(m)) if all(x is not None for x in m) else None
    for name,abbrev in [('Cardiomegaly','CM'),('Pleural Effusion','PE')]:
     end=metric_index[q['key'],q['seed'],stage,name];ret=ret_index.get((q['key'],q['seed'],name,'AUROC'));out[abbrev+'_final_AUROC']=end['AUROC'];out[abbrev+'_first_AUROC']=ret['first'] if ret else None;out[abbrev+'_retention_change']=ret['change'] if ret else None
    deltas=[out['CM_retention_change'],out['PE_retention_change']];out['CXR_two_disease_worst_AUROC_loss']=max(-x for x in deltas) if None not in deltas else None
   selection.append(out)
   if q['criterion']=='max_mAP' or (q['criterion']=='constrained' and q['epsilon']==.02):selprimary[pool,q['seed'],q['criterion']]=out
 csv_write('internal_selection_external',selection)
 dw,pop=cluster_weights([s['patient'] for s in studies],1000,plan['bootstrap']['descriptive_seed']);drawcache={}
 def selected_draws(key,seed):
  if (key,seed) in drawcache:return drawcache[key,seed]
  ds=[];loss=[]
  for j,c in enumerate(plan['classes']):
   m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[m];p=pred[f'{key}:{seed}:T3'][m,c['global_class_id']];b=bootstrap_metrics(y,p,dw[:,m]);ds.append(b['AP'])
   if c['name'] in ['Cardiomegaly','Pleural Effusion']:
    p0=pred[f'{key}:{seed}:{c["first_legal_stage"]}'][m,c['global_class_id']];loss.append(bootstrap_metrics(y,p0,dw[:,m])['AUROC']-b['AUROC'])
  ans={'macro_AP':np.mean(ds,axis=0),'CXR_worst_loss':np.max(loss,axis=0)};drawcache[key,seed]=ans;return ans
 costs=[]
 for pool in [14,20]:
  for seed in [2027,2028,2029]:
   a=selprimary[pool,seed,'max_mAP'];b=selprimary[pool,seed,'constrained'];row={'pool':pool,'seed':seed,'epsilon':.02,'max_mAP_key':a.get('key'),'constrained_key':b.get('key'),'source':'CXR'}
   if a['external_status']!='AVAILABLE' or b['external_status']!='AVAILABLE':row.update(status='OUT_OF_PREPARED_MATRIX',capability_cost=None)
   else:
    da=selected_draws(a['key'],seed);db=selected_draws(b['key'],seed);row.update(status='AVAILABLE',capability_cost=a['CXR_five_class_macro_AP']-b['CXR_five_class_macro_AP'],cost_CI=percentile_ci(da['macro_AP']-db['macro_AP'],1000),CXR_retention_benefit=a['CXR_two_disease_worst_AUROC_loss']-b['CXR_two_disease_worst_AUROC_loss'],benefit_CI=percentile_ci(da['CXR_worst_loss']-db['CXR_worst_loss'],1000))
   costs.append(row)
 csv_write('selection_cost',costs);csv_write('selection_cost_three_seed',three_seed_summary(costs,['capability_cost','CXR_retention_benefit'],['pool']))
 write('outputs/selection_results.json',{'all_frozen_mappings':selection,'epsilon02_cost':costs})
 # Validation numbers are copied, never inferred or statistically recomputed.
 import shutil
 for rel in ['B_validation_metrics.csv','B_validation_retention.csv','B_validation_operating_points.csv']:
  shutil.copyfile(B/'outputs'/rel,R/'outputs'/('inherited_'+rel))
 shutil.copyfile(V2/'outputs/B2_MAS_paired_CI.csv',R/'outputs/inherited_B2_validation_paired_CI.csv')
 write('evidence/statistics_acceptance.json',{'status':'PASS','utc':utc(),'logical_slots':len(pred),'unique_dataset_forward_passes':len(tasks),'image_count':len(records),'studies':len(studies),'patients':len(set(s['patient'] for s in studies)),'stage_rows_including_NA':len(result['stage_metrics']),'legal_stage_class_rows':sum(q['reason']!='NOT_INTRODUCED' for q in result['stage_metrics']),'independent_reaggregation_groups':len(checks),'independent_negative_flip_checks':len(flip_checks),'independent_paired_point_checks':len(independent_primary),'training_updates':0,'wall_seconds':time.monotonic()-start,'CPU_seconds':time.process_time()-cpu,'original_patient_count_not_multiplied_by_seed':True})
 print('STATISTICS_PASS',len(pred),len(result['stage_metrics']),time.monotonic()-start,flush=True)
if __name__=='__main__':main()
