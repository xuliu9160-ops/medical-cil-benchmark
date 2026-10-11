from common import *
import fcntl, time, gc, traceback, collections, subprocess
os.umask(0o077)
def state(**kwargs):write('queue/status.json',{'utc':utc(),'pid':os.getpid(),'GPU_enabled':False,'model_forward_calls':0,'training_updates':0,**kwargs})
def verify_models(torch):
 from remcil.training.checkpoint import load_checkpoint
 from remcil.protocol import ProtocolSpec
 spec=ProtocolSpec.from_dict(read(R/'private/protocol.json'));slots=read(R/'private/model_slots.catalog.json');verified=[]
 for i,s in enumerate(slots):
  state(phase='CPU_CHECKPOINT_IDENTITY',completed=i,total=len(slots))
  recpath=R/'private/model_identity'/ (s['slot_id'].replace(':','_')+'.json');p=pathlib.Path(s['checkpoint'])
  before=stat(p);assert before==s['R_current_stat'],'checkpoint stat drift'
  if recpath.exists():
   saved=read(recpath)
   if saved.get('status')=='PASS' and saved['raw_stat']==before and saved['checkpoint_sha256']==sha(p) and saved['model_tensor_sha256']==s['model_tensor_sha256'] and saved['preprocessing_sha256']==sha(R/'preprocessing.frozen.json'):
    verified.append(saved);continue
  # Original strict loader independently recomputes model tensor and architecture hashes.
  loaded=load_checkpoint(p,spec,expected_kind='canonical',expected_stage='T3' if s['stage']=='Joint' else s['stage'])
  assert loaded.model_state_sha256==s['model_tensor_sha256']
  assert all(v.dtype==torch.float32 for v in loaded.model.parameters())
  assert stat(p)==before
  rec={'slot_id':s['slot_id'],'key':s['key'],'seed':s['seed'],'stage':s['stage'],'checkpoint':str(p),'checkpoint_sha256':sha(p),'model_tensor_sha256':loaded.model_state_sha256,'architecture_sha256':loaded.architecture_sha256,'protocol_sha256':loaded.protocol_sha256,'seen_class_indices':list(loaded.seen_class_indices),'head':loaded.current_head_num_classes,'model_config':str(loaded.model_config),'preprocessing_sha256':sha(R/'preprocessing.frozen.json'),'float':'FP32','batch':8,'status':'PASS','utc':utc(),'raw_stat':before}
  assert stat(p)==before
  write(recpath,rec);verified.append(rec);del loaded;gc.collect()
 groups=collections.defaultdict(list)
 for s in verified:
  identity={k:s[k] for k in ['model_tensor_sha256','architecture_sha256','protocol_sha256','seen_class_indices','head','preprocessing_sha256','float','batch']}
  k=hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest();groups[k].append(s['slot_id'])
 write('private/model_identity.verified.json',verified);write('model_aliases.frozen.json',dict(groups))
 csvwrite('outputs/model_matrix.csv',[{k:s[k] for k in ['slot_id','key','seed','stage','checkpoint','checkpoint_sha256','model_tensor_sha256','architecture_sha256','protocol_sha256','head','status']} for s in verified])
 write('evidence/model_identity_acceptance.json',{'status':'PASS','logical_slots':len(verified),'unique_full_model_input_identities':len(groups),'model_forward_calls':0,'training_updates':0})

def run():
 lock=(R/'queue/cpu.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 torch=cpu();assert read(R/'authorization.json')['gpu_authorized_now'] is False
 assert read(R/'evidence/technical_numeric_acceptance.json')['status']=='PASS'
 assert read(R/'evidence/technical_visual_acceptance.json')['status']=='PASS'
 freeze=read(R/'cpu_freeze.json')
 for p,h in freeze['files'].items():assert sha(R/p)==h,('freeze drift',p)
 from volume_cpu import convert
 cohort=read(R/'private/cohort.before_decode.json');total=len(cohort)
 for i,c in enumerate(cohort):
  record=R/'private/qc'/(c['file']+'.json')
  if record.exists():
   old=read(record)
   if old.get('status')=='PASS' and old['identity']==sha(R/'preprocessing.frozen.json') and old['raw_stat']==stat(RAW/c['file']) and sha(R/old['cache_path'])==old['cache_sha256']:
    state(phase='RAD_DECODE_CACHE',completed=i+1,total=total,last_status='VERIFIED_REUSE');continue
  try:
   # Predeclared host-memory bound: isolate rather than jeopardize other jobs.
   m=c['metadata'];vox=int(float(m['final_numslices']))*int(float(m['final_square']))**2
   assert vox*32<10*1024**3,'CPU_MEMORY_BOUND: expected temporary arrays exceed 10 GiB'
   result=convert(c)
  except Exception as exc:
   result={'file':c['file'],'scan_id':c['scan_id'],'status':'QUARANTINED','reason':str(exc),'error_type':type(exc).__name__,'utc':utc(),'traceback':traceback.format_exc()};write(record,result)
  state(phase='RAD_DECODE_CACHE',completed=i+1,total=total,last_status=result['status']);print(json.dumps({'i':i+1,'n':total,'status':result['status'],'utc':utc()}),flush=True);gc.collect()
 verify_models(torch)
 state(phase='CPU_FINALIZE',completed=total,total=total)
 import finalize_cpu;finalize_cpu.main()
 state(phase='CPU_COMPLETE_GPU_HELD',completed=total,total=total,exit_condition='finite CPU work complete; no GPU auto start or monitoring')
if __name__=='__main__':
 try:run()
 except BlockingIOError:raise SystemExit('single instance lock occupied')
 except BaseException as exc:
  write('queue/failure.json',{'utc':utc(),'error':str(exc),'traceback':traceback.format_exc(),'GPU_started':False});state(phase='CPU_FAILED',reason=str(exc));raise
