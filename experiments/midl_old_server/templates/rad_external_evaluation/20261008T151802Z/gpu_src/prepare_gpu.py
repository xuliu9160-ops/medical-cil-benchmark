from gcommon import *
import numpy as np,shutil,subprocess,collections,time
start=time.monotonic();ready=read(R/'DATA_READINESS.json');assert ready['counts']['included_scans']==3630
for p,h in read(R/'cpu_freeze.json')['files'].items():assert sha(R/p)==h,('CPU freeze drift',p)
assert sha(R/'private/cohort.frozen.json')==ready['input_manifest_sha256']
write('gpu_authorization.json',{'utc':utc(),'user_instruction':'现在gpu应该是空出来了。可以排上我们的任务了','supersedes':'GPU hold in authorization.json; historical file preserved','GPU_inference_authorized':True,'training_updates':0,'scope':'63 frozen slots / 51 unique states RAD only; reuse existing CXR predictions; finite statistics and delivery; no new training'})
for n in ['completion.json','REPORT.md','DATA_READINESS.json','package_validation.json']:shutil.copy2(R/n,R/'evidence/gpu'/('CPU_'+n))
slots=read(R/'private/model_identity.verified.json');aliases=read(R/'model_aliases.frozen.json');assert len(slots)==63 and len(aliases)==51
ix={s['slot_id']:s for s in slots};tasks=[]
for i,(identity,sids) in enumerate(aliases.items()):
 tasks.append({'task_id':f'R{i:03d}','model_input_identity':identity,'slots':sids,'representative':sids[0],'worker':i%2,'model_tensor_sha256':ix[sids[0]]['model_tensor_sha256']})
write('queue/gpu/tasks.json',tasks)
cohort=read(R/'private/cohort.frozen.json');path=R/'private/rad_int16.npy';tmp=path.with_suffix('.building.npy')
# Build one shared contiguous read-only inference cache, verifying every original per-volume cache exactly once.
x=np.lib.format.open_memmap(tmp,mode='w+',dtype=np.int16,shape=(len(cohort),112,112,112))
for i,c in enumerate(cohort):
 p=R/c['cache_path'];assert sha(p)==c['cache_sha256'];a=np.load(p,allow_pickle=False);assert a.shape==(112,112,112) and a.dtype==np.int16;x[i]=a
x.flush();del x;os.replace(tmp,path)
write('private/rad_input_identity.json',{'utc':utc(),'count':len(cohort),'shape':[len(cohort),112,112,112],'dtype':'int16','sha256':sha(path),'input_manifest_sha256':sha(R/'private/cohort.frozen.json'),'label_mapping_sha256':sha(R/'label_mapping.frozen.json'),'preprocessing_sha256':sha(R/'preprocessing.frozen.json'),'individual_caches_verified':len(cohort)})
# CXR reuse: identity verification and independent study max, no model forward.
order=read(E/'private/input_order.json');studies=sorted([s for s in read(E/'private/studies.json') if s['eligible']],key=lambda s:s['study']);lookup={s['study']:i for i,s in enumerate(studies)};cxr=[]
for s in slots:
 sid=s['slot_id'];fbase=X if s['key'] in ['si_low','ewc_high'] else E
 if fbase==E:
  alias=read(E/'queue/slots'/(sid.replace(':','_')+'.json'));done=read(E/'queue'/(alias['task_id']+'.json'));assert done['freeze_sha256']==sha(E/'inference_freeze.json');path=E/'private/predictions'/(alias['task_id']+'.npy');assert done['model_hash']==s['model_tensor_sha256'];h=alias['prediction_sha256'];assert h==done['prediction_sha256']
 else:
  done=read(X/'queue'/(sid.replace(':','_')+'.json'));assert done['freeze_sha256']==sha(X/'freeze.json');assert done['model_hash']==s['model_tensor_sha256'];path=pathlib.Path(done['prediction_path']);h=done['prediction_sha256']
 assert done['status']=='COMPLETE' and sha(path)==h
 image=np.load(path,allow_pickle=False);assert image.shape==(len(order['studies']),s['head']);sp=np.full((len(studies),s['head']),-np.inf,dtype=np.float32)
 for j,study in enumerate(order['studies']):assert order['patients'][j]==studies[lookup[study]]['patient'];sp[lookup[study]]=np.maximum(sp[lookup[study]],image[j])
 independent=np.stack([image[np.array(order['studies'])==q['study']].max(0) for q in studies]);assert np.array_equal(sp,independent)
 out=R/'private/cxr_reuse'/(sid.replace(':','_')+'.npy');np.save(out,sp,allow_pickle=False)
 cxr.append({'slot_id':sid,'model_tensor_sha256':s['model_tensor_sha256'],'original_prediction':str(path),'original_sha256':h,'R_prediction':str(out.relative_to(R)),'sha256':sha(out),'original_record_sha256':sha(fbase/'queue'/(alias['task_id']+'.json' if fbase==E else sid.replace(':','_')+'.json'))})
write('private/cxr_reuse/manifest.json',cxr);shutil.copy2(E/'evaluation_plan.json',R/'private/cxr_reuse/original_plan.json');write('private/cxr_reuse/studies.json',studies)
write('evidence/gpu/CXR_reuse_acceptance.json',{'status':'PASS','logical_slots':len(cxr),'studies':len(studies),'patients':len({s['patient'] for s in studies}),'image_rows':len(order['studies']),'independent_aggregation_checked':True,'CXR_model_forward_calls':0,'E_X_completion_hashes':[sha(E/'completion.json'),sha(X/'completion.json')],'original_studies_sha256':sha(E/'private/studies.json'),'input_order_sha256':sha(E/'private/input_order.json')})
gpus=[{'index':0,'uuid':'@GPU0_UUID@'},{'index':1,'uuid':'@GPU1_UUID@'}]
plan={'utc':utc(),'GPUs':gpus,'technical_indices':list(range(8)),'technical_selection':'first 8 rows of frozen CT manifest; no label or score selection','technical_slots':['mas:2027:T0','mas:2027:T3'],'tolerance':read(R/'technical_plan.frozen.json')['future_GPU_numeric_tolerance'],'batch':8,'dtype':'FP32','eval':True,'inference_mode':True,'AMP':False,'TF32':False,'loader_workers':0,'threads_per_worker':1,'tail_batch':6,'training_updates':0,'raw':False,'stats_plan_sha256':sha(R/'statistics_plan.frozen.json')}
write('gpu_plan.frozen.json',plan)
# Exact forward code frozen before CPU references or GPU scores exist.
write('evidence/gpu/preprediction_identity.json',{'utc':utc(),'files':{str(p.relative_to(R)):sha(p) for p in [R/'gpu_src/gcommon.py',R/'gpu_src/prepare_gpu.py',R/'gpu_plan.frozen.json',R/'private/rad_input_identity.json',R/'private/cxr_reuse/manifest.json']},'formal_RAD_predictions_accessed':False,'new_CXR_forward_calls':0})
print('PREPARED',len(tasks),'unique tasks',time.monotonic()-start,flush=True)
