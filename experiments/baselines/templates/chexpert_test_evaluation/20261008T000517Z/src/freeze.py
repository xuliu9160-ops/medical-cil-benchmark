import os,sys,csv,collections,hashlib,zipfile,io,time,subprocess
import numpy as np
from runtime import *
from core import canonical_digest

def main():
 start=time.monotonic();changed=[];images=read(R/'private/all_images.json');slots=read(R/'private/model_slots.json')
 for q in images:
  if stat(q['file'])!=q['stat_end']:changed.append(q['image_id'])
 for s in slots:
  if stat(s['checkpoint'])!=s['checkpoint_stat'] or not s['completion_confirmed']:changed.append(s['slot_id'])
 assert not changed,changed
 threshold=R/'private/inherited/B/outputs/B_internal_study_thresholds.csv'
 assert sha(threshold)==sha(B/'outputs/B_internal_study_thresholds.csv')=='eacabe4a2076b45346e76d1c9f143c2ad1e1ad572f4720926dba6dcfceb37ba2'
 assert sha(B/'private/chexpert_test_groundtruth.csv')=='307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0'
 for q in read(R/'evidence/frozen_model_code_manifest.json'):assert sha(R/'private/frozen_model_code/remcil'/q['relative'])==q['sha256']
 plan=read(R/'evidence/P/evaluation_plan.json');plan['formal_execution']={'frozen_utc':utc(),'authorization':'current user explicit fixed111 inference+statistics; training0','P_plan_sha256':sha(P/'evaluation_plan.json'),'positive_four_cells':'Primary four-cell report in positive Study units as explicitly requested this turn; P positive-patient companion retained. This dataset has one Study per patient.','selection_tables':'V2 frozen pool14 and pool20 mapping; macro-AP mean of five test CXR T3 classes only when all valid; CM/PE signed changes and CXR two-class worst loss; capability cost=max_mAP selection macroAP minus constrained selection macroAP. Primary mapping epsilon .02; all mappings archived; out-of-matrix never replaced.','execution':True}
 write('evaluation_plan.json',plan)
 # One acceptance model and fixed first complete eight-image B batch, no label choice.
 records=[q for q in read(B/'private/B_validation_records.json') if q['frontal'] and len(q['zip_members'])==1];bi=read(B/'private/B_input_index.json');assert len(records)==202
 refslot=slots[0];cost=list(csv.DictReader(open(B/'outputs/B_inference_cost.csv')));c=next(q for q in cost if q['key']==refslot['key'] and int(q['seed'])==refslot['seed'] and q['stage']==refslot['stage'])
 cache=B/'private/B_score_cache'/f'{c["model_hash"]}_{c["input_hash"]}.npy';assert c['model_hash']==refslot['model_tensor_sha256']
 write('private/acceptance_selection.json',{'slot_id':refslot['slot_id'],'checkpoint':refslot['checkpoint'],'B_CPU_reference_cache':str(cache),'B_CPU_reference_cache_sha256':sha(cache),'B_original_input_sha256':c['input_hash'],'records':records[:8],'expected_image_hashes':bi['image_hashes'][:8],'selection':'first 8 eligible B images in exact frozen B order, one complete original batch; label/effect independent'})
 write('technical_plan.json',{'frozen_utc':utc(),'preprocessing':'P original decoder/normalise unchanged','tolerance':{'probability_rtol':1e-5,'probability_atol':1e-7,'source':'P evidence/preprocessing acceptance and original B model forward acceptance; retained for cross-device probability comparison before seeing outputs','criterion':'numpy allclose on every probability; errors and threshold-crossing margins recorded, not optimized'},'validation_images':8,'validation_model':refslot['slot_id'],'reference':'same checkpoint B saved CPU FP32 probability cache, hashed; reconstruct original normalization and image identities; no full validation metrics','test_smoke':'first original batch of 8 frozen ordered frontal images on the assigned device and first assigned model, reusable in its full prediction output','GPUs':[{'index':0,'uuid':'@GPU0_UUID@'},{'index':1,'uuid':'@GPU1_UUID@'}],'batch_size':8,'tail':'retain last incomplete batch','precision':'FP32','AMP':False,'TF32':False,'deterministic':True,'CUBLAS_WORKSPACE_CONFIG':':4096:8','threads_per_worker':1,'loader_workers':0,'training_updates':0})
 # Group only historical same tensor, keep every logical slot; each slot loaded/verified by worker.
 groups=collections.defaultdict(list)
 for s in slots:groups[s['model_tensor_sha256']].append(s['slot_id'])
 tasks=[{'task_id':f'G{i:03d}','model_hash':h,'slots':ss,'worker':i%2} for i,(h,ss) in enumerate(groups.items())]
 write('queue/tasks.json',tasks)
 write('input_identity.json',{'P_manifest_sha256':sha(P/'server_manifest.json'),'all_images_manifest_sha256':sha(R/'private/all_images.json'),'eligible_manifest_sha256':sha(R/'private/eligible_frontal.json'),'studies_sha256':sha(R/'private/studies.json'),'model_slots_sha256':sha(R/'private/model_slots.json'),'threshold_sha256':sha(threshold),'protocol_sha256':sha(R/'private/inherited/protocol.json'),'model_code_manifest_sha256':sha(R/'evidence/frozen_model_code_manifest.json'),'aggregation':'classwise max over exact ordered eligible frontal set per Study','precision':'FP32','batch':8,'image_stat_recheck':{'images':len(images),'changed':0},'checkpoint_stat_recheck':{'slots':len(slots),'changed':0},'unique_historical_groups':len(tasks)})
 write('evidence/asset_status_correction.json',{'utc':utc(),'current_asset_status':'P_COMPLETE_STABLE_518_FRONTAL_500_STUDIES_PATIENTS','V2_WAITING_ASSET':'historical inspection 2026-10-06T14:44:55 UTC of old raw directory, not current asset conclusion','I_identification':'2026-10-06T23:12:10 to 23:14:57 UTC','V2_independent_test_executed':False,'V2_completion':read(V2/'completion.json'),'historical_reports_unchanged':True})
 write('evidence/resource_snapshot.json',{'utc':utc(),'gpu_query':subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,name,memory.used,utilization.gpu','--format=csv,noheader'],text=True),'compute_processes':subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name','--format=csv,noheader'],text=True),'scheduler_status_counts':dict(collections.Counter(q['status'] for q in read(COORD/'state.json')['jobs'].values())),'owner':read(COORD/'owner.json'),'V2_controller_process_exists':Path('/proc/131510').exists(),'lock_mode':'existing GPU locks acquired nonblocking r+ by finite controller; no content writes, scheduler owner untouched','resource_authorization':'user confirms previous jobs completed, two idle healthy GPU use explicitly authorized','RAD':'not accessed/modified/waited on'})
 print('FROZEN',len(slots),len(tasks),len(images),'seconds',time.monotonic()-start,flush=True)
if __name__=='__main__':main()
