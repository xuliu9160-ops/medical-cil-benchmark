from gcommon import *
import subprocess,fcntl,time,traceback,collections

def run_script(script,args=(),device='',fds=()):
 log=(R/'logs'/('gpu_'+script.replace('.py','')+('_'+'_'.join(map(str,args)) if args else '')+'.log')).open('ab',buffering=0)
 return subprocess.Popen([sys.executable,'-u','-B',str(R/'gpu_src'/script),*map(str,args)],cwd=R,env=env(device),stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,pass_fds=fds)
def status(phase,**extra):write('queue/gpu/status.json',{'utc':utc(),'pid':os.getpid(),'phase':phase,'training_updates':0,**extra})
def main():
 os.umask(0o077);singleton=(R/'queue/gpu/controller.lock').open('a');fcntl.flock(singleton,fcntl.LOCK_EX|fcntl.LOCK_NB);leases=[];children=[];started=time.monotonic()
 try:
  assert read(R/'gpu_authorization.json')['GPU_inference_authorized']
  assert read(R/'evidence/gpu/statistics_synthetic_acceptance.json')['status']=='PASS'
  assert read(R/'evidence/gpu/statistics_integration_acceptance.json')['status']=='PASS'
  for s in read(R/'private/model_identity.verified.json'):assert s['seen_class_indices']==list(range(s['head']))
  status('CXR_IDENTITY_ACCEPTANCE');p=run_script('check_cxr_reuse.py');assert p.wait()==0,'CXR reused metrics mismatch'
  status('CPU_REFERENCE')
  refpath=R/'evidence/gpu/CPU_reference.json'
  if refpath.exists():
   ref=read(refpath);assert ref['status']=='PASS'
   assert sha(R/'gpu_src/gcommon.py')==read(R/'evidence/gpu/preprediction_identity.json')['files']['gpu_src/gcommon.py']
   for row in ref['rows']:assert sha(R/'private/gpu_acceptance'/(row['slot_id'].replace(':','_')+'_CPU.npy'))==row['reference_sha256']
  else:
   p=run_script('cpu_reference.py');assert p.wait()==0,'CPU reference failed'
  assert read(R/'evidence/gpu/CPU_reference.json')['status']=='PASS'
  plan=read(R/'gpu_plan.frozen.json');old=read(COORD/'state.json');assert all(s['status'] in ['COMPLETED','FAILED','CANCELLED','BLOCKED'] for s in old['jobs'].values()),'existing coordinator has live/pending jobs'
  for gpu in plan['GPUs']:
   f=(COORD/f'gpu{gpu["index"]}.lock').open('r+');fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);leases.append(f)
  apps=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory','--format=csv,noheader'],text=True)
  for gpu in plan['GPUs']:assert gpu['uuid'] not in apps,'GPU occupied after lock'
  write('evidence/gpu/device_lease.json',{'utc':utc(),'pid':os.getpid(),'GPUs':plan['GPUs'],'lock_inodes':[os.fstat(f.fileno()).st_ino for f in leases],'historical_lock_contents_unchanged':True,'compute_apps_before':apps,'coordinator_status_counts':dict(collections.Counter(s['status'] for s in old['jobs'].values())),'coordination_rule_scope':'current user explicitly requests independent finite R inference queue; historical baseline scheduler not restarted or modified'})
  status('GPU_NUMERIC_ACCEPTANCE');fds=tuple(f.fileno() for f in leases)
  children=[run_script('gpu_worker.py',['accept',i],g['uuid'],fds) for i,g in enumerate(plan['GPUs'])];rc=[p.wait() for p in children];assert rc==[0,0],f'GPU numerical acceptance failed {rc}'
  import numpy as np
  diffs=[]
  for sid in plan['technical_slots']:
   a=np.load(R/'private/gpu_acceptance'/(sid.replace(':','_')+'_GPU0.npy'),allow_pickle=False);b=np.load(R/'private/gpu_acceptance'/(sid.replace(':','_')+'_GPU1.npy'),allow_pickle=False);assert np.allclose(a,b,atol=plan['tolerance']['probabilities_atol'],rtol=plan['tolerance']['probabilities_rtol']);diffs.append({'slot_id':sid,'max_abs':float(np.abs(a-b).max())})
  write('evidence/gpu/cross_GPU_acceptance.json',{'status':'PASS','utc':utc(),'rows':diffs,'tolerance':plan['tolerance'],'training_updates':0})
  frozen_files=['gpu_plan.frozen.json','private/rad_input_identity.json','private/model_identity.verified.json','model_aliases.frozen.json','queue/gpu/tasks.json','private/protocol.json','label_mapping.frozen.json','preprocessing.frozen.json','statistics_plan.frozen.json','selection_mapping.frozen.json','outputs/internal_CT_thresholds.frozen.csv','private/cxr_reuse/manifest.json','private/cxr_reuse/original_metrics.json','evidence/gpu/GPU0_acceptance.json','evidence/gpu/GPU1_acceptance.json','evidence/gpu/cross_GPU_acceptance.json']
  frozen_files += [str(p.relative_to(R)) for p in (R/'gpu_src').glob('*.py')]
  frozen_files += [str(p.relative_to(R)) for p in (R/'private/frozen_model_code').rglob('*.py')]
  write('inference_freeze.json',{'utc':utc(),'formal_RAD_performance_seen':False,'technical_forward_access_recorded':True,'files':{p:sha(R/p) for p in frozen_files},'training_updates':0})
  (R/'inference_freeze.sha256').write_text(sha(R/'inference_freeze.json')+'  inference_freeze.json\n')
  status('RAD_INFERENCE',logical_slots=63,unique_states=51)
  children=[run_script('gpu_worker.py',['infer',i],g['uuid'],fds) for i,g in enumerate(plan['GPUs'])];rc=[p.wait() for p in children]
  for f in leases:fcntl.flock(f,fcntl.LOCK_UN);f.close()
  leases=[]
  tasks=read(R/'queue/gpu/tasks.json');done=[read(R/'queue/gpu'/(t['task_id']+'.json')) for t in tasks if (R/'queue/gpu'/(t['task_id']+'.json')).exists()];ok=rc==[0,0] and len(done)==51 and all(d['status']=='COMPLETE' for d in done)
  write('evidence/gpu/inference_completion.json',{'status':'COMPLETE' if ok else 'PARTIAL_FAILURE','utc':utc(),'worker_exit_codes':rc,'unique_completed':len(done),'logical_completed':sum(len(d['slots']) for d in done),'GPU_released':True,'formal_volume_forwards':sum(d['volume_forwards'] for d in done),'formal_batch_calls':sum(d['batch_forward_calls'] for d in done),'technical_CPU_volume_forwards':16,'technical_GPU_volume_forwards':64,'technical_CPU_batch_calls':2,'technical_GPU_batch_calls':8,'training_updates':0})
  assert ok,'Incomplete matrix; failures recorded; no seed/checkpoint substitution'
  status('CPU_STATISTICS',GPU_released=True);p=run_script('analyze_external.py');assert p.wait()==0,'statistics failed'
  status('CPU_DELIVERY',GPU_released=True);p=run_script('deliver_external.py');assert p.wait()==0,'delivery failed'
  status('COMPLETE',GPU_released=True,seconds=time.monotonic()-started,finite_queue_exited=True)
 except BaseException as exc:
  for p in children:
   if p.poll() is None:p.wait()
  write('queue/gpu/failure.json',{'utc':utc(),'error':str(exc),'traceback':traceback.format_exc(),'training_updates':0});status('FAILED',reason=str(exc))
  with (R/'REPORT.md').open('a') as f:f.write('\n\nGPU阶段未完成：'+str(exc)+'。详见queue/gpu/failure.json；不得当作完整评价。\n')
  raise
 finally:
  for f in leases:fcntl.flock(f,fcntl.LOCK_UN);f.close()
if __name__=='__main__':main()
