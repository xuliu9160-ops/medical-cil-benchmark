import argparse,time,hashlib,os,gc,traceback,csv
import numpy as np
from runtime import *
from core import canonical_digest,study_max

def forward(model,x,torch):
 with torch.inference_mode():
  logits=model(((torch.from_numpy(np.array(x)).unsqueeze(1).float()/255.-.5)/.25).to('cuda:0'))
  if not torch.isfinite(logits).all():raise ValueError('nonfinite logits')
  p=logits.sigmoid().cpu().numpy()
  if not np.isfinite(p).all() or ((p<0)|(p>1)).any():raise ValueError('invalid probabilities')
 return p

def main():
 ap=argparse.ArgumentParser();ap.add_argument('mode',choices=['accept','infer']);ap.add_argument('worker',type=int);args=ap.parse_args();start=time.monotonic();torch=torch_cpu_or_gpu()
 plan=read(R/'technical_plan.json');gpu=plan['GPUs'][args.worker]
 assert os.environ['CUDA_VISIBLE_DEVICES']==gpu['uuid'] and torch.cuda.device_count()==1
 device={'index':gpu['index'],'uuid':gpu['uuid'],'name':torch.cuda.get_device_name(0),'capability':list(torch.cuda.get_device_capability(0))};slots={s['slot_id']:s for s in read(R/'private/model_slots.json')}
 if args.mode=='accept':
  sel=read(R/'private/acceptance_selection.json');slot=slots[sel['slot_id']];model,mh=load_model(slot,torch,'cuda:0');x=np.load(R/'private/validation_uint8.npy',allow_pickle=False);ref=np.load(R/'private/validation_CPU_reference.npy',allow_pickle=False)
  p=forward(model,x,torch);p2=forward(model,x,torch);tol=plan['tolerance'];ok=np.allclose(p,ref,rtol=tol['probability_rtol'],atol=tol['probability_atol']);assert p.shape==ref.shape
  sid=[q['study'] for q in sel['records']];pat=[q['patient'] for q in sel['records']];_,_,sp=study_max(p,sid,pat);_,_,sr=study_max(ref,sid,pat)
  thresholds=list(csv.DictReader(open(R/'private/inherited/B/outputs/B_internal_study_thresholds.csv')));near=[]
  for q in thresholds:
   c=int(q['class_id'])
   if q['key']==slot['key'] and int(q['seed'])==slot['seed'] and c<p.shape[1]:
    t=float(q['threshold']);near.append({'class_id':c,'point':q['point'],'threshold':t,'min_abs_CPU_probability_minus_threshold':float(np.min(np.abs(ref[:,c]-t))),'threshold_decision_differences':int(np.count_nonzero((p[:,c]>=t)!=(ref[:,c]>=t)))})
  result={'status':'PASS' if ok and np.allclose(sp,sr,rtol=tol['probability_rtol'],atol=tol['probability_atol']) and np.array_equal(p,p2) else 'FAIL','utc':utc(),'device':device,'model_tensor_sha256':mh,'slot_id':slot['slot_id'],'samples':len(x),'probability_shape':list(p.shape),'probability_max_abs':float(np.max(np.abs(p-ref))),'relative_max_with_floor_1e7':float(np.max(np.abs(p-ref)/np.maximum(np.abs(ref),1e-7))),'Study_max_abs':float(np.max(np.abs(sp-sr))),'repeat_max_abs':float(np.max(np.abs(p-p2))),'tolerance':tol,'threshold_near_checks':near,'class_order':read(R/'private/inherited/protocol.json')['global_classes'][:p.shape[1]],'input_sha256':sha(R/'private/validation_uint8.npy'),'reference_sha256':sha(R/'private/validation_CPU_reference.npy'),'eval':not model.training,'precision':'float32','AMP':False,'TF32':False,'batch_forward_calls':2,'seconds':time.monotonic()-start,'training_updates':0}
  write(f'evidence/GPU{args.worker}_acceptance.json',result);print(result,flush=True)
  if result['status']!='PASS':raise RuntimeError('Fixed CPU/GPU tolerance or deterministic acceptance failed')
  return
 assert read(R/f'evidence/GPU{args.worker}_acceptance.json')['status']=='PASS'
 x=np.load(R/'private/test_uint8.npy',mmap_mode='r',allow_pickle=False);assert sha(R/'private/test_uint8.npy')==read(R/'evidence/input_cache.json')['test_uint8_sha256']
 tasks=[t for t in read(R/'queue/tasks.json') if t['worker']==args.worker];code=read(R/'inference_freeze.json');failures=[]
 for task in tasks:
  tid=task['task_id'];done=R/f'queue/{tid}.json';cache=R/f'private/predictions/{tid}.npy';taskstart=time.monotonic()
  try:
   if done.exists():
    d=read(done)
    if d['status']=='COMPLETE' and d['freeze_sha256']==sha(R/'inference_freeze.json') and sha(cache)==d['prediction_sha256']:
     for sid in task['slots']:
      slotfile=R/'queue/slots'/(sid.replace(':','_')+'.json')
      if slotfile.exists():assert read(slotfile)['prediction_sha256']==d['prediction_sha256']
      else:write(slotfile,{'status':'COMPLETE','slot_id':sid,'task_id':tid,'prediction_sha256':d['prediction_sha256'],'model_hash':task['model_hash'],'cache_identity':d['cache_identity'],'utc':utc(),'recovered_from_verified_group_completion':True})
     continue
    if d['status']=='COMPLETE':raise ValueError('complete cache identity mismatch; not overwritten')
   write(f'queue/worker{args.worker}.json',{'status':'RUNNING','task':tid,'utc':utc(),'pid':os.getpid(),'device':device})
   loaded_slots=[];model=None
   for sid in task['slots']:
    candidate,mh=load_model(slots[sid],torch,'cpu');assert mh==task['model_hash'];loaded_slots.append({'slot_id':sid,'actual_tensor_hash':mh,'strict_structure_and_class_order':True})
    if model is None:model=candidate.to('cuda:0')
    else:del candidate
   candidate=None
   model.eval();identity=canonical_digest({'tensor_hash':task['model_hash'],'input_sha256':sha(R/'private/test_uint8.npy'),'code_sha256':code['forward_source_sha256'],'model_code_sha256':code['model_code_manifest_sha256'],'plan_sha256':code['plan_sha256'],'aggregation':'Study max frontal','dtype':'FP32','batch':8,'device_uuid':device['uuid'],'head':model.head.num_classes})
   chunks=[];calls=0
   for n in range(0,len(x),8):
    chunks.append(forward(model,x[n:n+8],torch));calls+=1
    if n==0 and task==tasks[0]:
     # Fixed tiny test schema gate; first batch is retained, never discarded/re-forwarded.
     assert chunks[0].shape==(8,model.head.num_classes)
     write(f'evidence/GPU{args.worker}_test_smoke.json',{'status':'PASS','utc':utc(),'samples':8,'model_hash':mh,'shape':list(chunks[0].shape),'finite':True,'min_probability':float(chunks[0].min()),'max_probability':float(chunks[0].max()),'schema':'FP32 probability image x protocol-prefix classes','input_fixed':True,'prediction_reused_in_full_output':True,'parameter_search':False})
   probs=np.concatenate(chunks);assert probs.shape==(518,model.head.num_classes)
   cache.parent.mkdir(parents=True,exist_ok=True);tmp=cache.with_suffix('.npy.partial')
   with tmp.open('wb') as f:np.save(f,probs,allow_pickle=False)
   os.replace(tmp,cache)
   record={'status':'COMPLETE','utc':utc(),'task_id':tid,'logical_slots':loaded_slots,'model_hash':task['model_hash'],'cache_identity':identity,'prediction_sha256':sha(cache),'shape':list(probs.shape),'device':device,'freeze_sha256':sha(R/'inference_freeze.json'),'batch_forward_calls':calls,'unique_dataset_forward_passes':1,'seconds':time.monotonic()-taskstart,'training_updates':0,'AMP':False,'TF32':False}
   write(done,record)
   for sid in task['slots']:write('queue/slots/'+sid.replace(':','_')+'.json',{'status':'COMPLETE','slot_id':sid,'task_id':tid,'prediction_sha256':record['prediction_sha256'],'model_hash':task['model_hash'],'cache_identity':identity,'utc':utc()})
   print('COMPLETE',tid,len(task['slots']),round(record['seconds'],2),flush=True);del model,candidate,probs,chunks;gc.collect();torch.cuda.empty_cache()
  except Exception as exc:
   failures.append({'task_id':tid,'error':str(exc),'traceback':traceback.format_exc()});write(f'queue/{tid}_failure.json',failures[-1]);print('FAILED',tid,str(exc),flush=True)
 write(f'queue/worker{args.worker}.json',{'status':'COMPLETE' if not failures else 'PARTIAL_FAILURE','utc':utc(),'device':device,'seconds':time.monotonic()-start,'failures':failures,'training_updates':0})
 if failures:raise SystemExit(2)
if __name__=='__main__':main()
