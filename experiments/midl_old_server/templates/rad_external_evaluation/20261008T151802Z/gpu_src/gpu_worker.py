from gcommon import *
import numpy as np,time,gc,traceback

def main():
 mode=sys.argv[1];w=int(sys.argv[2]);plan=read(R/'gpu_plan.frozen.json');device=plan['GPUs'][w];assert os.environ['CUDA_VISIBLE_DEVICES']==device['uuid'];torch=torch_setup();assert torch.cuda.device_count()==1
 slots={s['slot_id']:s for s in read(R/'private/model_identity.verified.json')};x=np.load(R/'private/rad_int16.npy',mmap_mode='r',allow_pickle=False)
 if mode=='accept':
  rows=[];a=np.array(x[plan['technical_indices']]);tol=plan['tolerance']
  for sid in plan['technical_slots']:
   model=load(slots[sid],torch,'cuda:0');p=forward(model,a,torch,'cuda:0');p2=forward(model,a,torch,'cuda:0');ref=np.load(R/'private/gpu_acceptance'/(sid.replace(':','_')+'_CPU.npy'),allow_pickle=False)
   ok=p.shape==ref.shape and np.allclose(p,ref,atol=tol['probabilities_atol'],rtol=tol['probabilities_rtol']) and np.array_equal(p,p2)
   out=R/'private/gpu_acceptance'/(sid.replace(':','_')+f'_GPU{w}.npy');np.save(out,p,allow_pickle=False)
   rows.append({'slot_id':sid,'status':'PASS' if ok else 'FAIL','max_abs_CPU_difference':float(np.abs(p-ref).max()),'repeat_exact':bool(np.array_equal(p,p2)),'shape':list(p.shape),'prediction_sha256':sha(out),'head_indices':slots[sid]['seen_class_indices'],'input_tensor_sha256':hashlib.sha256(a.tobytes()).hexdigest()});del model;gc.collect();torch.cuda.empty_cache()
  write(f'evidence/gpu/GPU{w}_acceptance.json',{'status':'PASS' if all(r['status']=='PASS' for r in rows) else 'FAIL','utc':utc(),'device':device,'device_name':torch.cuda.get_device_name(0),'rows':rows,'tolerance':tol,'precision':'FP32','AMP':False,'TF32':False,'eval':True,'training_updates':0,'batch_forward_calls':4,'volume_forwards':32})
  assert all(r['status']=='PASS' for r in rows);return
 assert mode=='infer';assert read(R/f'evidence/gpu/GPU{w}_acceptance.json')['status']=='PASS'
 freeze=read(R/'inference_freeze.json')
 for rel,h in freeze['files'].items():assert sha(R/rel)==h,('freeze drift',rel)
 assert sha(R/'private/rad_int16.npy')==read(R/'private/rad_input_identity.json')['sha256']
 tasks=[t for t in read(R/'queue/gpu/tasks.json') if t['worker']==w];failures=[]
 for task in tasks:
  tid=task['task_id'];out=R/'private/predictions'/(tid+'.npy');done=R/'queue/gpu'/(tid+'.json');s=slots[task['representative']];start=time.monotonic()
  try:
   identity=digest({'model':task['model_input_identity'],'input':read(R/'private/rad_input_identity.json'),'code':freeze['files'],'batch':8,'dtype':'FP32','device_uuid':device['uuid']})
   if done.exists():
    old=read(done)
    if old.get('status')=='COMPLETE':assert old['cache_identity']==identity and sha(out)==old['prediction_sha256'];continue
   model=load(s,torch,'cuda:0');chunks=[];calls=0
   for n in range(0,len(x),8):
    p=forward(model,x[n:n+8],torch,'cuda:0');assert p.shape==(min(8,len(x)-n),s['head']);chunks.append(p);calls+=1
    if calls==1 or calls%25==0:
     write(f'queue/gpu/worker{w}.json',{'status':'RUNNING','utc':utc(),'pid':os.getpid(),'task_id':tid,'completed_batches_current_model':calls,'total_batches_current_model':(len(x)+7)//8,'completed_volumes_current_model':n+len(p),'training_updates':0})
   pred=np.concatenate(chunks);assert pred.shape==(len(x),s['head']);temp=out.with_suffix('.npy.partial')
   with temp.open('wb') as f:np.save(f,pred,allow_pickle=False)
   os.replace(temp,out)
   rec={'status':'COMPLETE','utc':utc(),'task_id':tid,'slots':task['slots'],'cache_identity':identity,'prediction_sha256':sha(out),'model_tensor_sha256':s['model_tensor_sha256'],'inference_freeze_sha256':sha(R/'inference_freeze.json'),'volume_forwards':len(x),'batch_forward_calls':calls,'tail_batch':len(x)%8,'seconds':time.monotonic()-start,'device':device,'training_updates':0}
   write(done,rec)
   for sid in task['slots']:write('queue/gpu/slots/'+sid.replace(':','_')+'.json',{'status':'COMPLETE','slot_id':sid,'task_id':tid,'prediction_sha256':rec['prediction_sha256'],'cache_identity':identity})
   del model,chunks,pred;gc.collect();torch.cuda.empty_cache();print('COMPLETE',tid,len(task['slots']),rec['seconds'],flush=True)
  except Exception as exc:
   failure={'task_id':tid,'utc':utc(),'reason':str(exc),'traceback':traceback.format_exc(),'attempts':1,'automatic_retry':False};write('queue/gpu/'+tid+'_failure.json',failure);failures.append(failure)
   if 'model' in locals():del model
   gc.collect();torch.cuda.empty_cache()
 write(f'queue/gpu/worker{w}.json',{'status':'COMPLETE' if not failures else 'PARTIAL_FAILURE','utc':utc(),'pid':os.getpid(),'failures':failures,'training_updates':0})
 if failures:raise SystemExit(2)
if __name__=='__main__':main()
