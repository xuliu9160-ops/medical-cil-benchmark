"""Finite twelve-slot supplement; unchanged E forward, no training path."""
import fcntl,time,gc,os,subprocess,traceback
import numpy as np
from locations import *
from forward import forward
from core import canonical_digest

def main():
 started=time.monotonic();lock=(R/'queue/instance.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 frozen=read(R/'freeze.json')
 for rel,h in frozen['files'].items():assert sha(R/rel)==h,rel
 assert sha(E/'private/test_uint8.npy')==read(R/'input_identity.json')['E_input_cache_sha256']
 gpu=frozen['device'];assert os.environ['CUDA_VISIBLE_DEVICES']==gpu['uuid']
 lease=(COORD/f'gpu{gpu["index"]}.lock').open('r+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
 active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid,gpu_uuid','--format=csv,noheader'],text=True);assert gpu['uuid'] not in active,'device has existing compute owner'
 write('evidence/device_lease.json',{'utc':utc(),'pid':os.getpid(),'device':gpu,'existing_lock_inode':os.fstat(lease.fileno()).st_ino,'lock_content_unchanged':True,'compute_apps_before':active})
 torch=torch_cpu_or_gpu();assert torch.cuda.device_count()==1
 accepted=read(E/f'evidence/GPU{gpu["index"]}_acceptance.json');assert accepted['status']=='PASS' and accepted['device']['uuid']==gpu['uuid'];assert torch.cuda.get_device_name(0)==accepted['device']['name']
 slots=read(R/'private/model_slots.json');x=np.load(E/'private/test_uint8.npy',allow_pickle=False,mmap_mode='r');fail=[];calls=0
 try:
  for slot in slots:
   sid=slot['slot_id'];done=R/'queue'/f'{sid.replace(":","_")}.json'
   try:
    if done.exists():
     rec=read(done);assert rec['freeze_sha256']==sha(R/'freeze.json') and rec['status']=='COMPLETE' and sha(rec['prediction_path'])==rec['prediction_sha256'];continue
    if slot['E_alias']:
     p=slot['E_prediction'];assert sha(p['path'])==p['sha256'];write(done,{'status':'COMPLETE','slot_id':sid,'utc':utc(),'freeze_sha256':sha(R/'freeze.json'),'prediction_path':p['path'],'prediction_sha256':p['sha256'],'origin':'E_REUSE','E_alias':slot['E_alias'],'model_hash':slot['model_tensor_sha256'],'batch_forward_calls':0,'seconds':0,'training_updates':0});continue
    t=time.monotonic();model,mh=load_model(slot,torch,'cuda:0');chunks=[];batches=0
    for n in range(0,len(x),8):
     out=forward(model,x[n:n+8],torch);assert out.shape==(min(8,len(x)-n),slot['head']) and out.dtype==np.float32;chunks.append(out);batches+=1
    pred=np.concatenate(chunks);assert pred.shape==(518,slot['head']);p=R/'private/predictions'/f'{sid.replace(":","_")}.npy';p.parent.mkdir(exist_ok=True);temp=p.with_suffix('.partial')
    with temp.open('wb') as f:np.save(f,pred,allow_pickle=False)
    os.replace(temp,p);calls+=batches
    write(done,{'status':'COMPLETE','slot_id':sid,'utc':utc(),'freeze_sha256':sha(R/'freeze.json'),'prediction_path':str(p),'prediction_sha256':sha(p),'origin':'X_NEW','model_hash':mh,'batch_forward_calls':batches,'seconds':time.monotonic()-t,'training_updates':0,'device':gpu,'schema_check':'PASS; every batch retained','cache_identity':canonical_digest({'model_hash':mh,'input':read(R/'input_identity.json'),'forward_sha256':sha(R/'src/forward.py'),'model_code_identity':read(E/'input_identity.json')['model_code_manifest_sha256'],'dtype':'FP32','AMP':False,'TF32':False,'batch':8,'head':slot['head'],'aggregation':'Study_max_frontal'})})
    print('COMPLETE',sid,batches,round(time.monotonic()-t,2),flush=True);del model,chunks,pred,out;gc.collect();torch.cuda.empty_cache()
   except Exception as ex:
    err={'slot_id':sid,'error':str(ex),'traceback':traceback.format_exc(),'utc':utc()};fail.append(err);write('queue/'+sid.replace(':','_')+'_failure.json',err)
 finally:
  fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
  write('evidence/inference_completion.json',{'status':'COMPLETE' if not fail else 'PARTIAL_FAILURE','utc':utc(),'seconds':time.monotonic()-started,'new_batch_calls_this_attempt':calls,'training_updates':0,'GPU_released':True,'failures':fail,'technical_extra_forward_calls':0,'E_technical_acceptance_reused':True})
 if fail:raise SystemExit(2)
if __name__=='__main__':main()
