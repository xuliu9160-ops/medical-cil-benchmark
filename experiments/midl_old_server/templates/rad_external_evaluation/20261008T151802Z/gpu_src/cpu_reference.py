from gcommon import *
import numpy as np,time,gc
assert os.environ.get('CUDA_VISIBLE_DEVICES')==''
plan=read(R/'gpu_plan.frozen.json');torch=torch_setup();slots={s['slot_id']:s for s in read(R/'private/model_identity.verified.json')};x=np.load(R/'private/rad_int16.npy',mmap_mode='r',allow_pickle=False);a=np.array(x[plan['technical_indices']]);rows=[]
for sid in plan['technical_slots']:
 t=time.monotonic();model=load(slots[sid],torch,'cpu');p=forward(model,a,torch,'cpu');out=R/'private/gpu_acceptance'/(sid.replace(':','_')+'_CPU.npy');np.save(out,p,allow_pickle=False);rows.append({'slot_id':sid,'reference_sha256':sha(out),'input_tensor_sha256':hashlib.sha256(a.tobytes()).hexdigest(),'samples':len(a),'shape':list(p.shape),'seconds':time.monotonic()-t,'model_tensor_sha256':slots[sid]['model_tensor_sha256']});del model;gc.collect()
write('evidence/gpu/CPU_reference.json',{'status':'PASS','utc':utc(),'rows':rows,'batch_calls':len(rows),'volume_forwards':len(rows)*len(a),'training_updates':0,'technical_only':True});print('CPU_REFERENCE_PASS',flush=True)
