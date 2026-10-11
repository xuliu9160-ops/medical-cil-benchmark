import os,sys,time,collections,csv,gc,ast
import numpy as np
from locations import *
from threshold_function import thresholds

def main():
 start=time.monotonic();assert read(E/'completion.json')['status']=='COMPLETE' and read(E/'package_validation.json')['status']=='PASS'
 original=read(E/'inference_freeze.json')
 for field in ['forward_source_sha256','statistics_source_sha256']:
  for p,h in original[field].items():assert sha(E/p)==h
 ident=read(E/'input_identity.json');cache=read(E/'evidence/input_cache.json');assert sha(E/'private/test_uint8.npy')==cache['test_uint8_sha256']
 for n,k in [('eligible_frontal.json','eligible_manifest_sha256'),('studies.json','studies_sha256')]:assert sha(E/'private'/n)==ident[k]
 images=read(E/'private/eligible_frontal.json');assert len(images)==518
 assert all(stat(q['file'])==q['stat_end'] for q in images)
 lock=read(V2/'outputs/pool20_selection_lock.json');assert sha(V2/'outputs/pool20_selection_lock.json')==sha(E/'private/pool20_selection_lock.json')
 chosen=[q for q in lock['selections'] if q['criterion']=='max_mAP' or q['criterion']=='constrained' and q['epsilon']==.02]
 assert [(q['seed'],q['key']) for q in chosen]==[(2027,'si_low'),(2027,'si'),(2028,'mas_lambda_0p25'),(2028,'si'),(2029,'si_low'),(2029,'ewc_high')]
 write('selection_mapping.json',{'source_sha256':sha(V2/'outputs/pool20_selection_lock.json'),'original_frozen_utc':lock['utc'],'selections':chosen,'E_results_previously_visible':True,'new_objects_chosen_only_by_prior_internal_dev':True})
 refs=read(E/'private/model_slots.json');refidx={(s['key'],s['seed'],s['stage']):s for s in refs}
 torch=torch_cpu_or_gpu();sys.path.insert(0,str(R/'private/frozen_model_code'))
 from remcil.training.checkpoint import load_checkpoint
 from remcil.protocol import ProtocolSpec
 spec=ProtocolSpec.from_dict(read(R/'private/inherited/protocol.json'));slots=[];jobs=[]
 for origin,key,seed in [(B,'si_low',2027),(V2,'si_low',2029),(V2,'ewc_high',2029)]:
  job=next(j for j in read(origin/'configs/c_matrix.json') if j['name']==f'{key}_s{seed}');assert job['strength']==(300 if key=='si_low' else 30000)
  root=origin/'runs'/job['name'];verification=read(root/'verification.json');assert verification['status']=='COMPLETED'
  assert read(root/'status.json')['status']=='COMPLETED'
  jobs.append({'key':key,'seed':seed,'root':str(root),'job':job,'verification_sha256':sha(root/'verification.json')})
  for stage in ['T0','T1','T2','T3']:
   p=root/'checkpoints'/f'canonical_{stage}.pt';before=stat(p);loaded=load_checkpoint(p,spec,expected_kind='canonical',expected_stage=stage);assert before==stat(p)
   slot={'slot_id':f'{key}:{seed}:{stage}','key':key,'seed':seed,'stage':stage,'run_id':job['name'],'checkpoint':str(p),'checkpoint_stat':before,'model_tensor_sha256':loaded.model_state_sha256,'architecture_sha256':loaded.architecture_sha256,'protocol_sha256':loaded.protocol_sha256,'seen_class_indices':list(loaded.seen_class_indices),'head':loaded.current_head_num_classes,'model_config':str(loaded.model_config),'learned_classes':[c['name'] for c in read(E/'evaluation_plan.json')['classes'] if c['global_class_id'] in loaded.seen_class_indices],'method_parameters':{'method':job['method'],'strength':job['strength'],'damping':job['damping']},'completion_source_sha256':sha(root/'verification.json'),'strict_structure_tensor_protocol_verified':True,'model_stat_verified_utc':utc()}
   equivalent=[s for s in refs if s['seed']==seed and s['stage']==stage and s['model_tensor_sha256']==loaded.model_state_sha256]
   if equivalent:
    ref=next((s for s in equivalent if s['key']==job['method']),equivalent[0]);slot['E_alias']=ref['slot_id'];record=read(E/'queue/slots'/(ref['slot_id'].replace(':','_')+'.json'));group=read(E/f'queue/{record["task_id"]}.json');pred=E/f'private/predictions/{record["task_id"]}.npy'
    assert sha(pred)==record['prediction_sha256']==group['prediction_sha256'] and group['model_hash']==loaded.model_state_sha256
    assert group['freeze_sha256']==sha(E/'inference_freeze.json') and group['shape']==[518,loaded.current_head_num_classes]
    assert stat(ref['checkpoint'])==ref['checkpoint_stat'];slot['E_prediction']={'path':str(pred),'sha256':sha(pred),'record_sha256':sha(E/f'queue/{record["task_id"]}.json'),'cache_identity':group['cache_identity']}
   else:slot['E_alias']=None
   slots.append(slot);print('MODEL',slot['slot_id'],'REUSE' if equivalent else 'NEW',flush=True);del loaded;gc.collect()
 write('private/model_slots.json',slots);write('private/run_sources.json',jobs)
 # Read only internal dev manifests/predictions. No external probabilities accessed for thresholds.
 import pyarrow as pa
 pa.set_cpu_count(1);pa.set_io_thread_count(1)
 import pandas as pd
 from remcil.data.manifest_dataset import rows_from_records
 from remcil.evaluation.artifacts import anonymous_id
 mappings={};manifest_info={}
 for stage in ['T0','T2']:
  p=PROJECT/'data/benchmark_v0.2.0/manifests'/f'mimic_{stage.lower()}_dev.parquet';h=sha(p);assert h==read(R/'private/inherited/protocol.json')['data_binding']['manifest_sha256'][f'mimic_{stage.lower()}_dev']
  df=pd.read_parquet(p);rows=rows_from_records(df.to_dict('records'),spec.global_classes);views={(str(q.patient_id),str(q.study_id),str(q.dicom_id)):q.selected_view for q in df.itertuples()}
  mm={anonymous_id('native_2d',r.sample_key):{'study':r.study_id,'patient':r.patient_id,'view':views[(r.patient_id,r.study_id,r.dicom_id)]} for r in rows};assert len(mm)==len(rows);mappings[stage]=mm;manifest_info[stage]={'path':str(p),'sha256':h,'rows':len(rows)}
 oldfile=B/'outputs/B_internal_study_thresholds.csv';assert sha(oldfile)=='eacabe4a2076b45346e76d1c9f143c2ad1e1ad572f4720926dba6dcfceb37ba2';old=list(csv.DictReader(open(oldfile)));out=[];audits=[]
 for job in jobs:
  for cid,stage in [(1,'T0'),(10,'T2')]:
   p=Path(job['root'])/'predictions'/f'dev_{stage}.parquet';st=stat(p);h=sha(p);df=pd.read_parquet(p);df=df[df.source=='native_2d'];assert not df.sample_id.duplicated().any();mm=mappings[stage];groups={};unmatched=[];views=collections.Counter()
   for q in df.itertuples():
    if q.sample_id not in mm:unmatched.append(q.sample_id);continue
    meta=mm[q.sample_id];views[str(meta['view'])]+=1
    if str(meta['view']) not in ['AP','PA','frontal_ap','frontal_pa']:continue
    col=list(q.class_ids).index(cid)
    if not q.valid_masks[col]:continue
    y=int(q.targets[col]);prob=float(q.probabilities[col]);assert y in [0,1] and np.isfinite(prob) and 0<=prob<=1
    groups.setdefault(meta['study'],[]).append((y,prob,meta['patient']))
   conflicts=[k for k,v in groups.items() if len({x[0] for x in v})!=1 or len({x[2] for x in v})!=1];reason='UNMATCHED_OR_CONFLICT' if unmatched or conflicts else None
   yy=np.array([v[0][0] for k,v in sorted(groups.items()) if k not in conflicts]);pp=np.array([max(x[1] for x in v) for k,v in sorted(groups.items()) if k not in conflicts]);ts=thresholds(yy,pp) if not reason else {'sensitivity90':None,'youden':None}
   slot=next(s for s in slots if (s['key'],s['seed'],s['stage'])==(job['key'],job['seed'],stage));source={'prediction_path':str(p),'prediction_sha256':h,'manifest':manifest_info[stage],'model_tensor_sha256':slot['model_tensor_sha256'],'run_verification_sha256':job['verification_sha256'],'views':dict(views),'unmatched':len(unmatched),'conflicts':len(conflicts),'internal_dev_only':True}
   # At T0 require exact original per-image predictions/targets/masks identity in addition to tensor identity before aliasing original threshold.
   alias=None
   if cid==1 and slot['E_alias']:
    alias_key=slot['E_alias'].split(':')[0];ref=refidx[alias_key,job['seed'],'T0'];rp=Path(ref['checkpoint']).parents[1]/'predictions/dev_T0.parquet';rdf=pd.read_parquet(rp);rdf=rdf[rdf.source=='native_2d'].sort_values('sample_id');a=df.sort_values('sample_id')
    assert np.array_equal(a.sample_id.values,rdf.sample_id.values)
    for field in ['probabilities','targets','valid_masks','class_ids']:assert np.array_equal(np.stack(a[field]),np.stack(rdf[field])),field
    alias={'source_key':alias_key,'source_seed':job['seed'],'source_stage':'T0','source_csv_sha256':sha(oldfile),'reference_prediction_sha256':sha(rp),'exact_dev_predictions_targets_masks_and_ids_equal':True}
   assert stat(p)==st
   for point,t in ts.items():
    if alias:
     prior=next(q for q in old if q['key']==alias['source_key'] and int(q['seed'])==job['seed'] and int(q['class_id'])==cid and q['point']==point);assert abs(float(prior['threshold'])-t)<1e-15;t=float(prior['threshold'])
    out.append({'key':job['key'],'seed':job['seed'],'class_id':cid,'class_name':'Cardiomegaly' if cid==1 else 'Pleural Effusion','stage_locked':stage,'point':point,'threshold':t,'unit':'frontal study max','studies':len(yy),'positive':int(yy.sum()),'negative':int(len(yy)-yy.sum()),'status':'AVAILABLE' if t is not None else 'NA','reason':reason,'source_mode':'EXACT_T0_ALIAS' if alias else 'ORIGINAL_INTERNAL_DEV_STUDY_MAX','source':source,'alias':alias})
   audits.append({'key':job['key'],'seed':job['seed'],'class_id':cid,'source':source,'unmatched_ids':unmatched,'conflict_studies':conflicts})
   print('THRESHOLDS',job['key'],job['seed'],cid,len(yy),ts,flush=True)
 assert len(out)==12
 write('private/threshold_mapping_audit.json',audits);write('thresholds.json',out)
 with (R/'outputs/new_thresholds.csv').open('w',newline='') as f:
  fields=['key','seed','class_id','class_name','stage_locked','point','threshold','unit','studies','positive','negative','status','reason','source_mode'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(out)
 plan=read(E/'evaluation_plan.json');plan['pool20_supplement']={'new_slots':12,'new_winners':[['si_low',2027],['si_low',2029],['ewc_high',2029]],'primary_selection_rules':['max_mAP','constrained_epsilon_0.02'],'new_threshold_scope':[1,10],'other_class_operating_points':'OUT_OF_SCOPE','CM_PE_winner_retention_contrast':'(T3-tau)_constrained minus (T3-tau)_max_mAP; positive favors constrained retention','winner_contrast_repetitions':10000,'winner_contrast_role':'descriptive supplemental; not original E MAS primary','cost':'max_mAP winner macro_AP minus constrained winner macro_AP','benefit':'max_mAP winner max(CM_loss,PE_loss) minus constrained winner max(CM_loss,PE_loss)','selection_cost_benefit_repetitions':1000,'E_test_results_previously_seen':True,'no_external_selection':True,'training_updates':0}
 write('evaluation_plan.json',plan);write('input_identity.json',{'E_input_identity_sha256':sha(E/'input_identity.json'),'E_inference_freeze_sha256':sha(E/'inference_freeze.json'),'E_completion_sha256':sha(E/'completion.json'),'E_input_cache_sha256':sha(E/'private/test_uint8.npy'),'E_input_order_sha256':sha(E/'private/input_order.json'),'E_studies_sha256':sha(E/'private/studies.json'),'E_eligible_sha256':sha(E/'private/eligible_frontal.json'),'frontal':518,'Studies':500,'patients':500,'unchanged_raw_frontal_stat':518,'redecode':0,'AP_PA':'NOT_PROVIDED','view_source':'official_filename'})
 write('evidence/preparation.json',{'status':'PASS','utc':utc(),'seconds':time.monotonic()-start,'slots':len(slots),'reused_T0':sum(bool(s['E_alias']) for s in slots),'new_unique_states':len({s['model_tensor_sha256'] for s in slots if not s['E_alias']}),'threshold_associations':len(out),'available_thresholds':sum(q['status']=='AVAILABLE' for q in out),'training_updates':0,'CPU_model_forward':0,'GPU_forward':0})
 print('PREPARATION_PASS',flush=True)
if __name__=='__main__':main()
