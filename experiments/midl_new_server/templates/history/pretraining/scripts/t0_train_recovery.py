"""Independent fixed-budget T0 vanilla entry. No ContinualRunner or smoke invocation."""
import sys,pathlib,json,time,os,traceback,datetime,hashlib,subprocess,random,fcntl
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code/src'));sys.path.insert(0,str(R/'scripts'))
import torch,numpy as np
from dino_init import initialize,file_sha
from remcil.training.runner import RunPlan
from remcil.training.runtime import configure_runtime
from remcil.training.config import SchedulerConfig
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.engine import mixed_train_step
import remcil.training.engine as engine_module
_original_bce=engine_module.masked_bce_with_logits
def checked_bce(logits,targets,mask):
 if not bool(torch.isfinite(targets).all() & ((targets>=0)&(targets<=1)).all()):
  write(R/'outputs/t0/dino/invalid_target_diagnostic.json',{'device':str(targets.device),'shape':list(targets.shape),'cpu_targets_repr':repr(targets.detach().cpu().tolist()),'origin':'GPU input immediately before original BCE'})
 return _original_bce(logits,targets,mask)
engine_module.masked_bce_with_logits=checked_bce
from remcil.training.rng import capture_rng_state,restore_rng_state
from remcil.training.checkpoint import save_resume_checkpoint,save_canonical_checkpoint,load_checkpoint,model_state_sha256,state_sha256,architecture_sha256
from remcil.data.synthetic import build_mixed_stage_loader,epoch_order_seed
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions
from remcil.evaluation.stage_report import evaluate_stage

def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(path,data):
 path.parent.mkdir(parents=True,exist_ok=True);p=path.with_suffix(path.suffix+'.partial');p.write_text(json.dumps(data,indent=2,allow_nan=False));p.replace(path)
def setup(arm):
 config=json.loads((R/f'configs/{arm}.json').read_text());plan=RunPlan.from_json(R/f'configs/{arm}.json')
 torch.set_num_threads(4);configure_runtime(plan.config);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 assert plan.config.epochs_per_stage==10 and plan.config.batch_size=={'native_2d':32,'native_3d':8}
 assert plan.config.model_init_seed==plan.config.head_init_seed==plan.config.base_data_order_seed==2027
 assert config['_cvpr']['test_forbidden'] and config['_cvpr']['total_updates']==9050
 assert config['_cvpr']['scope']=='T0 only; dev only'
 assert plan.config.model_config.encoder.layer_norm_eps==1e-6
 provider=plan.build_provider()
 # Fail closed for any provider request outside the two T0 train/dev manifests.
 original=provider._rows
 def rows(name):
  assert name in {'mimic_t0_train','ctrate_t0_train','mimic_t0_dev','ctrate_t0_dev'},name
  return original(name)
 provider._rows=rows
 def forbidden(*a,**k):raise RuntimeError('Test and future-stage access forbidden')
 provider.eval_loaders=forbidden
 ds=provider.train_datasets('T0');assert {k:len(v) for k,v in ds.items()}=={'native_2d':30240,'native_3d':7239}
 def loader(epoch):
  return build_mixed_stage_loader(plan.spec,ds,batch_size=plan.config.batch_size,shuffle=True,data_order_seed=epoch_order_seed(2027,epoch),drop_last=False)
 assert len(loader(0))==905
 return config,plan,provider,loader

def finite_tensor_list(values):
 vals=list(values)
 return bool(torch.stack([torch.isfinite(v).all() for v in vals]).all())
def hooks(model,opt):
 def before(opt,args,kwargs):
  grads=[p.grad for p in model.parameters() if p.grad is not None]
  if not grads or not finite_tensor_list(grads):raise FloatingPointError('Invalid gradient before optimizer update')
  return None
 def after(opt,args,kwargs):
  if not finite_tensor_list(model.parameters()):raise FloatingPointError('Nonfinite parameter after update')
 opt.register_step_pre_hook(before);opt.register_step_post_hook(after)

def identity(arm,config,plan):
 return {'scope':'T0_dev_only','initialization':config['_initialization'],'config_sha256':file_sha(R/f'configs/{arm}.json'),'code_sha256':code_hash(),'architecture_sha256':architecture_sha256(plan.config.model_config),'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'visible_device':'cuda:0','resume_semantics':'complete epoch boundary; next epoch loader rebuilt from epoch_order_seed(2027,epoch)'}
def resume_identity_ok(loaded,ident):
 auth=json.loads((R/'evidence/dino_recovery_authorization.json').read_text())
 if loaded.run_provenance==ident:return
 assert loaded.run_provenance==auth['from_identity'],'Unexpected source checkpoint identity'
 assert loaded.epoch==7 and loaded.global_step==6335
 protected=set(auth['from_identity'])-{'gpu_uuid'}
 assert all(ident[k]==auth['from_identity'][k] for k in protected),'Non-device training identity changed'
 assert ident['recovery_entry_sha256']==file_sha(pathlib.Path(__file__))
 assert file_sha(R/'outputs/t0/dino/resume.pt')==auth['source_checkpoint_sha256']
 selection=json.loads((R/'outputs/queue/selection.json').read_text())
 assert ident['gpu_uuid'] in selection['allowed_uuids'] and ident['gpu_uuid']==selection['selected']['uuid']

def code_hash():
 files=sorted((R/'code/src').rglob('*.py'))+[R/'scripts/dino_init.py',R/'scripts/t0_train.py']
 return hashlib.sha256(json.dumps({str(p.relative_to(R)):file_sha(p) for p in files},sort_keys=True).encode()).hexdigest()
def save(path,model,plan,opt,sched,epoch,ident,complete=False):
 return save_resume_checkpoint(path,model=model,spec=plan.spec,current_stage='T0',model_init_seed=2027,head_init_seed=2027,optimizer=opt,scheduler=sched,rng_state=capture_rng_state(),epoch=epoch,global_step=sched.current_step,method_name='vanilla',consolidation_complete=complete,protocol_path=plan.protocol_path,run_provenance=ident)

def technical():
 out=R/'outputs/technical_gpu6';out.mkdir(parents=True,exist_ok=True)
 assert not (out/'update_ledger.json').exists(),'Technical updates already attempted; inspect ledger before any rerun'
 ledger={'attempted':0,'completed':0,'limit':10};write(out/'update_ledger.json',ledger);results=[]
 for arm in ['scratch','dino']:
  config,plan,provider,loader=setup(arm);model,_=initialize(plan.config.model_config,config['_initialization']);model=model.cuda();opt=build_optimizer(model,plan.config.optimizer);sched=build_scheduler(opt,SchedulerConfig(total_steps=9050,warmup_steps=905,min_lr_ratio=.1));hooks(model,opt)
  batch=next(iter(loader(0)));torch.cuda.reset_peak_memory_stats();start=time.monotonic();prev=model.head.state_dict()['weight'].detach().clone() if 'weight' in model.head.state_dict() else next(model.head.parameters()).detach().clone()
  ledger['attempted']+=1;write(out/'update_ledger.json',ledger)
  result=mixed_train_step(model,batch,opt,plan.spec,stage='T0');sched.step();torch.cuda.synchronize()
  ledger['completed']+=1;write(out/'update_ledger.json',ledger)
  assert all(x.loss is None or np.isfinite(x.loss) for x in result.per_source)
  delta=float((next(model.head.parameters()).detach()-prev).abs().max());assert delta>0
  ident=identity(arm,config,plan);save(out/f'{arm}_technical.pt',model,plan,opt,sched,0,ident)
  before={'model':model_state_sha256(model.state_dict()),'optimizer':state_sha256(opt.state_dict()),'scheduler':state_sha256(sched.state_dict()),'rng':state_sha256(capture_rng_state())}
  loaded=load_checkpoint(out/f'{arm}_technical.pt',plan.spec);reload_model=loaded.model.cuda();o2=build_optimizer(reload_model,plan.config.optimizer);s2=build_scheduler(o2,SchedulerConfig(total_steps=9050,warmup_steps=905,min_lr_ratio=.1));loaded.restore_runtime(o2,s2)
  after={'model':model_state_sha256(reload_model.state_dict()),'optimizer':state_sha256(o2.state_dict()),'scheduler':state_sha256(s2.state_dict()),'rng':state_sha256(capture_rng_state())};assert before==after
  results.append({'arm':arm,'updates':1,'loss':result.loss,'source_losses':{s.source:s.loss for s in result.per_source},'head_delta':delta,'seconds':time.monotonic()-start,'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'state_reload_hashes':before,'state_reload_passed':True})
  del loaded,reload_model,o2,s2,model,opt,sched,batch;torch.cuda.empty_cache()
 write(R/'evidence/technical_checks.json',{'passed':True,'total_optimizer_updates':ledger['completed']+2,'previous_gpu4_updates':2,'results':results,'formal_initialization':'fresh model/optimizer/scheduler/runtime RNG for each arm; these checkpoints never accepted by formal entry'})
 print(json.dumps(results),flush=True)

def train(arm):
 assert json.loads((R/'evidence/feature_equivalence.json').read_text())['passed']
 assert json.loads((R/'evidence/technical_checks.json').read_text())['passed']
 assert arm=='dino','Recovery entry is DINO only'
 config,plan,provider,loader=setup(arm);ident=identity(arm,config,plan);ident['recovery_entry_sha256']=file_sha(pathlib.Path(__file__));out=R/'outputs/t0'/arm;out.mkdir(parents=True,exist_ok=True)
 lock=(out/'run.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 status=out/'status.json'
 if status.exists() and json.loads(status.read_text())['status']=='COMPLETED':print(arm,'already complete');return
 model,_=initialize(plan.config.model_config,config['_initialization']);start_epoch=0
 ckpt=out/'resume.pt'
 assert ckpt.exists(),'Recovery checkpoint required; fresh training forbidden'
 if ckpt.exists():
  loaded=load_checkpoint(ckpt,plan.spec);resume_identity_ok(loaded,ident)
  assert loaded.epoch*905==loaded.global_step and 0<=loaded.epoch<=10
  model=loaded.model;start_epoch=loaded.epoch
 model=model.cuda();opt=build_optimizer(model,plan.config.optimizer);sched=build_scheduler(opt,SchedulerConfig(total_steps=9050,warmup_steps=905,min_lr_ratio=.1));hooks(model,opt)
 if ckpt.exists():
  loaded.restore_runtime(opt,sched)
  assert state_sha256(opt.state_dict())==state_sha256(loaded.optimizer_state_dict)
  assert state_sha256(sched.state_dict())==state_sha256(loaded.scheduler_state)
  assert state_sha256(capture_rng_state())==state_sha256(loaded.rng_state)
  write(R/'evidence/dino_device_resume.json',{'utc':utc(),'epoch':loaded.epoch,'step':loaded.global_step,'original_gpu':loaded.run_provenance['gpu_uuid'],'actual_gpu':ident['gpu_uuid'],'optimizer_scheduler_rng_equal':True,'original_identity':loaded.run_provenance,'current_identity':ident})
  del loaded
 if not ckpt.exists():save(ckpt,model,plan,opt,sched,0,ident)
 torch.cuda.reset_peak_memory_stats();start=time.monotonic();session_start=sched.current_step
 write(out/'identity.json',ident);write(out/'resolved_config.json',config)
 def progress(state,**extra):
  payload={'status':state,'arm':arm,'utc':utc(),'global_step':sched.current_step,'budget':9050,'epochs_completed':sched.current_step//905,'wall_seconds_this_process':time.monotonic()-start,'prior_attempt_wall_seconds':3422.9990753250895,'total_active_wall_seconds':3422.9990753250895+time.monotonic()-start,'gpu_uuid':ident['gpu_uuid'],'peak_allocated_bytes':torch.cuda.max_memory_allocated(),'peak_reserved_bytes':torch.cuda.max_memory_reserved(),**extra};write(status,payload);print(json.dumps(payload),flush=True)
 try:
  progress('RUNNING',start_epoch=start_epoch)
  with (out/'steps.jsonl').open('a') as log:
   for epoch in range(start_epoch,10):
    exposure={s:0 for s in plan.spec.source_names};loss_sum=0.;epoch_start=time.monotonic()
    for i,batch in enumerate(loader(epoch)):
     for source,sb in batch:
      assert bool(torch.isfinite(sb.target).all() & ((sb.target>=0)&(sb.target<=1)).all()),'CPU target out of range: '+source
     lr=sched.get_last_lr();result=mixed_train_step(model,batch,opt,plan.spec,stage='T0')
     if not np.isfinite(result.loss):raise FloatingPointError('Nonfinite loss')
     sched.step();loss_sum+=result.loss
     for s in result.per_source:exposure[s.source]+=s.batch_size
     if sched.current_step%25==0 or sched.current_step<=2:
      elapsed=time.monotonic()-start;step_sec=elapsed/(sched.current_step-session_start)
      progress('RUNNING',epoch=epoch,step_in_epoch=i+1,loss=result.loss,source_losses={s.source:s.loss for s in result.per_source},lr=lr,seconds_per_update=step_sec,eta_seconds=(9050-sched.current_step)*step_sec)
      log.write(json.dumps({'step':sched.current_step,'loss':result.loss,'lr':lr,'source_losses':{s.source:s.loss for s in result.per_source}})+'\n');log.flush()
    assert i+1==905 and exposure=={'native_2d':28960,'native_3d':7239}
    save(ckpt,model,plan,opt,sched,epoch+1,ident)
    write(out/f'epoch_{epoch+1:02d}.json',{'epoch':epoch+1,'global_step':sched.current_step,'source_exposures':exposure,'loss_mean':loss_sum/905,'wall_seconds':time.monotonic()-epoch_start,'resume_path':str(ckpt)})
   assert sched.current_step==9050
   progress('EVALUATING_DEV')
   save(out/'complete.pt',model,plan,opt,sched,10,ident,True)
   save_canonical_checkpoint(out/'canonical_T0.pt',model=model,spec=plan.spec,current_stage='T0',model_init_seed=2027,head_init_seed=2027,method_name='vanilla',protocol_path=plan.protocol_path,run_provenance=ident)
   predictions=collect_stage_predictions(model,plan.spec,provider.dev_loaders('T0'),'T0');details=save_predictions(predictions,plan.spec,out/'dev_predictions.parquet','dev');report=evaluate_stage(plan.spec,'T0',predictions)
   metrics={'stage_report':report.to_dict(),'per_source_per_class':details}
   for field in ['AP','AUROC']:
    disease=[]
    for idx in range(6):
     vals=[x[field] for x in details if x['class_id']==idx and x[field] is not None]
     disease.append(float(np.mean(vals)) if vals else None)
    metrics[field+'_source_then_disease_macro']=float(np.mean([x for x in disease if x is not None]));metrics[field+'_per_disease']=disease
   metrics['per_source_macro']={s:{k:float(np.mean([d[k] for d in details if d['source']==s and d[k] is not None])) for k in ['AP','AUROC']} for s in plan.spec.source_names}
   write(out/'dev_metrics.json',metrics);progress('COMPLETED',exit_code=0,dev_metrics=str(out/'dev_metrics.json'))
 except BaseException as e:
  progress('FAILED',error=repr(e),traceback=traceback.format_exc(),exit_code=1);raise
if __name__=='__main__':
 if sys.argv[1]=='technical':technical()
 elif sys.argv[1] in ['scratch','dino']:train(sys.argv[1])
 else:raise ValueError('Allowed: technical, scratch, dino')
