"""Isolated synthetic complete-matrix integration test; no real predictions read."""
from gcommon import *
import gcommon,analyze_external as analysis,numpy as np,shutil,time
real=R;fixture=R/'private/synthetic_statistics';fixture.mkdir(exist_ok=True)
for d in ['private/predictions','private/cxr_reuse','queue/gpu','outputs/external','evidence/gpu']:(fixture/d).mkdir(parents=True,exist_ok=True)
slots=read(real/'private/model_identity.verified.json');tasks=read(real/'queue/gpu/tasks.json');mapping=read(real/'label_mapping.frozen.json');rng=np.random.default_rng(314)
for n in ['private/model_identity.verified.json','queue/gpu/tasks.json','label_mapping.frozen.json','selection_mapping.frozen.json','outputs/internal_CT_thresholds.frozen.csv']:shutil.copyfile(real/n,fixture/n)
gcommon.R=fixture;analysis.R=fixture
write('inference_freeze.json',{'synthetic':True});names=list(mapping['targets']);N=40;M=24
cohort=[{'patient_id':'SYNTHETIC_RAD_'+str(i//2),'targets':{name:int((i+j)%3==0) for j,name in enumerate(names)}} for i in range(N)];cohort[1]['targets']['Lung Opacity']=None;write('private/cohort.frozen.json',cohort)
original_classes=[{'name':name} for name in names];write('private/cxr_reuse/original_plan.json',{'classes':original_classes});studies=[{'patient':'SYNTHETIC_CXR_'+str(i),'targets':[int((i+j)%3==0) for j in range(5)],'mask':[True]*5} for i in range(M)];write('private/cxr_reuse/studies.json',studies)
ix={s['slot_id']:s for s in slots};cxr=[]
for t in tasks:
 s=ix[t['representative']];a=rng.uniform(.02,.98,(N,s['head'])).astype('float32');p=fixture/'private/predictions'/(t['task_id']+'.npy');np.save(p,a)
 write('queue/gpu/'+t['task_id']+'.json',{'status':'COMPLETE','task_id':t['task_id'],'inference_freeze_sha256':sha(fixture/'inference_freeze.json'),'prediction_sha256':sha(p),'slots':t['slots'],'volume_forwards':N,'batch_forward_calls':5,'seconds':1.,'tail_batch':0,'training_updates':0,'device':{'index':t['worker']}})
for s in slots:
 p=fixture/'private/cxr_reuse'/(s['slot_id'].replace(':','_')+'.npy');np.save(p,rng.uniform(.02,.98,(M,s['head'])).astype('float32'));cxr.append({'slot_id':s['slot_id'],'R_prediction':str(p.relative_to(fixture)),'sha256':sha(p)})
write('private/cxr_reuse/manifest.json',cxr);start=time.monotonic();analysis.main()
assert read(fixture/'evidence/gpu/statistics_acceptance.json')['status']=='PASS'
gcommon.R=real;write('evidence/gpu/statistics_integration_acceptance.json',{'status':'PASS','utc':utc(),'synthetic_matrix_slots':63,'synthetic_RAD_rows':N,'synthetic_CXR_rows':M,'real_model_forwards':0,'real_RAD_predictions_accessed':False,'checks':'entire staged metrics/retention/10000 bootstrap paired selections/four-cell/workpoints/independent verification pipeline','seconds':time.monotonic()-start})
print('FULL_SYNTHETIC_PIPELINE_PASS',flush=True)
