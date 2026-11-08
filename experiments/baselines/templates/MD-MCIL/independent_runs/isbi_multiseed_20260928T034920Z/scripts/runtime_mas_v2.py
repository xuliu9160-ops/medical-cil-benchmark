"""ISBI orchestration only. Historical training modules remain immutable."""
import os,sys,json,hashlib,inspect,contextlib,copy,gc,subprocess
from pathlib import Path
B=Path(__file__).resolve().parents[1]
R=B.parents[1]
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix(p.suffix+'.partial');q.write_text(json.dumps(d,indent=2)+'\n');os.replace(q,p)
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def build_method(cfg):
 if cfg.get('study'):
  from remcil.methods.regularizer_study import build
  return build(cfg['method'],cfg['strength'],cfg.get('variant','original'))
 from remcil.cli.registry import entry_for
 return entry_for(cfg['method']).from_dict(cfg)
def gpu_check(job):
 row=subprocess.check_output(['nvidia-smi','-i',str(job['gpu']),'--query-gpu=index,uuid,name','--format=csv,noheader'],text=True).strip().split(', ')
 assert row[1]==job['gpu_uuid'] and os.environ['CUDA_VISIBLE_DEVICES']==str(job['gpu']),(row,job['gpu_uuid'])
 return {'physical_index':int(row[0]),'uuid':row[1],'model':row[2],'CUDA_VISIBLE_DEVICES':os.environ['CUDA_VISIBLE_DEVICES'],'logical_device':'cuda:0'}
def raw_checkpoint(path):
 import torch
 d=torch.load(path,map_location='cpu',weights_only=False,mmap=True)
 from remcil.training.checkpoint import model_state_sha256
 assert model_state_sha256(d['model_state_dict'])==d['model_state_sha256']
 return d
def merged_state(d,path):
 import torch
 st=d.get('method_state')
 if d.get('method_state_ref'):
  p=Path(path).parent/d['method_state_ref']['path']
  payload=torch.load(p,map_location='cpu',weights_only=False,mmap=True)
  st=payload['method_state']
  from remcil.training.checkpoint import state_sha256
  assert state_sha256(st)==d['method_state_ref']['sha256']
 def merge(a,b):
  if not isinstance(a,dict) or not isinstance(b,dict):return b
  out=dict(a)
  for k,v in b.items():out[k]=merge(out[k],v) if k in out else v
  return out
 if d.get('method_runtime_state') is not None:st=merge(st,d['method_runtime_state'])
 return st

def launch(job,prepare=False):
 if job.get('reproduction_mode')=='local' and job.get('local_t0_identity'):
  assert sha(job['local_t0_identity'])==job['local_t0_identity_sha256'], 'T0 binding changed'
  binding=read(job['local_t0_identity']);assert binding['status']=='VERIFIED_LOCAL_T0'
  assert binding['model_sha256']==job['expected_t0_hash']
  for asset,digest in binding['files'].items():assert sha(asset)==digest, 'Bound T0 asset changed: '+asset
 if job.get('reproduction_mode')=='local' and job.get('t0_semantics'):
  assert sha(job['t0_semantics'])==job['t0_semantics_sha256'], 'T0 semantic receipt changed'
  semantics=read(job['t0_semantics']);assert semantics['status']=='PASS'
  for asset,digest in {**semantics['files'],**semantics['pixel_files']}.items():assert sha(asset)==digest, 'T0 semantic input changed: '+asset
 import torch
 from remcil.training.runner import RunPlan,ContinualRunner,StageContext
 from remcil.training.method import MethodAdapter
 from remcil.training.rng import capture_rng_state,restore_rng_state
 from remcil.training.checkpoint import model_state_sha256,save_resume_checkpoint
 from remcil.training.optimizer import build_optimizer
 from remcil.training.scheduler import build_scheduler
 from remcil.models.factory import build_initial_model
 from remcil.training.provenance import run_identity,git_state,environment
 torch.set_num_threads(1)
 @contextlib.contextmanager
 def isolated(model=None):
  rng=capture_rng_state();modes=[(m,m.training) for m in model.modules()] if model is not None else []
  buffers={n:t.detach().clone() for n,t in model.named_buffers()} if model is not None else {}
  try:yield
  finally:
   restore_rng_state(rng)
   for m,flag in modes:m.training=flag
   if model is not None:
    with torch.no_grad():
     for n,t in model.named_buffers():
      if not torch.equal(t,buffers[n]):raise RuntimeError('side recording changed model buffer '+n)
  
 class Collector(MethodAdapter):
  name='isbi_t0_capture'
  def __init__(self):self.adapters={};self.saved={};self.steps=0;self.complete=False
  def on_stage_start(self,ctx):
   assert ctx.stage_index==0
   with isolated(ctx.model):
    for name,cfg in job['capture_methods'].items():
     m=build_method(cfg)
     if name in self.saved:m.load_state_dict(self.saved[name])
     m.on_stage_start(ctx);self.adapters[name]=m
  def extra_loss(self,model,current):
   with isolated(model):
    for name,m in self.adapters.items():
     extra=m.extra_loss(model,current)
     if extra is not None and (name!='si' or float(extra.detach())!=0):raise RuntimeError('nonzero/non-SI T0 penalty')
   return None
  def post_step(self,model,current):
   with isolated(model):
    for m in self.adapters.values():m.post_step(model,current)
   self.steps+=1
  def on_epoch_end(self,ctx,epoch):
   with isolated(ctx.model):
    for m in self.adapters.values():m.on_epoch_end(ctx,epoch)
  def on_stage_end(self,ctx):
   with isolated(ctx.model):
    for m in self.adapters.values():m.on_stage_end(ctx)
   self.complete=True
  def state_dict(self):return {'collected_states':{n:m.state_dict() for n,m in self.adapters.items()} if self.adapters else self.saved,'steps':self.steps,'complete':self.complete}
  def load_state_dict(self,s):
   if s:self.saved=s['collected_states'];self.steps=s['steps'];self.complete=s['complete']
  def describe(self):return {**super().describe(),'hyperparameters':job['capture_methods'],'recording':'isolated global RNG; method-owned generators retained; SI true task gradient/displacement; DER++ true pre-update logits'}
 
 p=RunPlan.from_json(job['plan']);m=Collector() if job['kind']=='t0' else build_method(read(job['method_config']))
 if job.get('lambda_mas') is not None:
  original_start=m.on_stage_start
  def audited_stage_start(ctx):
   assert m.config.lambda_mas==job['lambda_mas']
   write(ctx.output_dir/('effective_lambda_'+ctx.stage+'.json'),{'lambda_mas':m.config.lambda_mas,'stage':ctx.stage,'before_first_update':True,'optimizer_recreated_by_historical_runner':True})
   return original_start(ctx)
  m.on_stage_start=audited_stage_start

 if prepare:
  identity=run_identity(p.spec,p.config,m,p.data)
  assert not identity['git']['dirty'] and identity['git']['commit'], 'Commit the materialized code snapshot before freezing'
  if job.get('reproduction_mode')=='local' and Path(p.config.release_freeze).exists():raise FileExistsError('Local release freeze already exists; refusing overwrite')
  p.build_provider().assert_formal_ready()
  write(p.config.release_freeze,{'git_commit':identity['git']['commit'],'protocol_sha256':identity['protocol_sha256'],'common_config_sha256':identity['common_config_sha256'],'method_hyperparameters':{m.name:identity['method_hyperparameters']},'data_config':p.data,'readiness':'GO','budget_approval':('user-invoked local replay of the frozen budget' if job.get('reproduction_mode')=='local' else 'explicit user ISBI multiseed fixed matrix'),'execution':{'cuda_visible_devices':str(job['gpu'])},'reference_run_id':job.get('reference_run_id'),'adapter_sha256':sha(__file__),'local_job_sha256':hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':')).encode()).hexdigest() if job.get('reproduction_mode')=='local' else None})
  return
 if job.get('reproduction_mode')=='local':
  frozen=read(p.config.release_freeze);assert frozen['adapter_sha256']==sha(__file__), 'Orchestration code changed after freezing'
  assert frozen['local_job_sha256']==hashlib.sha256(json.dumps(job,sort_keys=True,separators=(',',':')).encode()).hexdigest(), 'Job changed after freezing'
 physical=gpu_check(job)
 class Runner(ContinualRunner):
  def run_stage(self,stage,*,allow_resume=True):
   if stage=='T0' and job.get('t0_source') and not job.get('native_t0_adoption') and not self.layout.resume(stage).exists() and not (hasattr(self.layout,'complete') and self.layout.complete(stage).exists()):self.adopt()
   if stage=='T0' and job.get('native_t0_adoption'):
    source=raw_checkpoint(job['t0_source']);assert source['model_state_sha256']==job['expected_t0_hash'];del source
   result=super().run_stage(stage,allow_resume=allow_resume)
   if stage=='T0':
    from revision_guards import check_t0
    check_t0(job,result.canonical_model_state_sha256,self.layout.root)
   return result
  def adopt(self):
   self._admit();self.layout.prepare()
   source=job['t0_source'];d=raw_checkpoint(source)
   if job.get('expected_t0_hash'):assert d['model_state_sha256']==job['expected_t0_hash']
   sp=read(job['t0_source_plan']);target=read(job['plan'])
   keys=['model_config','optimizer','epochs_per_stage','batch_size','base_data_order_seed','model_init_seed','head_init_seed','warmup_ratio','min_lr_ratio','drop_last']
   for k in keys:assert sp['run'][k]==target['run'][k],('T0 setting',k)
   assert d['epoch']==self.config.epochs_per_stage
   steps=len(self._build_loader('T0',0));assert d['global_step']==steps*self.config.epochs_per_stage
   assert d['protocol_snapshot']['stages'][0]==p.spec.to_dict()['stages'][0], 'T0 stage definition mismatch'
   for n,v in d['data_manifest_sha256'].items():
    if '_t0_' in n and p.spec.to_dict()['data_binding']['manifest_sha256'][n]!=v:
     ev=read(job['t0_semantics'] if job.get('reproduction_mode')=='local' else B/'evidence/T0_CROSS_PROTOCOL_SEMANTICS.json');assert ev['status']=='PASS'
     pair=next(x for x in ev['checks'] if x['cohort']==n)
     assert set([v,p.spec.to_dict()['data_binding']['manifest_sha256'][n]])==set(pair['file_sha256'])
     assert all(sha(path)==h for path,h in zip(pair['paths'],pair['file_sha256']))
   model=build_initial_model(self.config.model_config,self.spec.cumulative_head_size('T0'),self.config.model_init_seed,self.config.head_init_seed)
   model.load_state_dict(d['model_state_dict']);model.to(self.device)
   opt=build_optimizer(model,self.config.optimizer);sched=build_scheduler(opt,self._scheduler_config(steps));opt.load_state_dict(d['optimizer_state_dict']);sched.load_state_dict(d['scheduler_state']);restore_rng_state(d['rng_state'])
   kwargs=dict(spec=self.spec,stage='T0',stage_index=0,model=model,optimizer=opt,scheduler=sched,steps_per_epoch=steps,epochs=self.config.epochs_per_stage,source_checkpoint_path=None,source_model_state_sha256=None,output_dir=self.layout.root,device=self.device,estimation_loader_factory=lambda:self._estimation_loaders('T0'))
   if 'current_dev_loader_factory' in inspect.signature(StageContext).parameters:kwargs['current_dev_loader_factory']=lambda:self.provider.dev_loaders('T0')
   if 'current_dataset_factory' in inspect.signature(StageContext).parameters:kwargs['current_dataset_factory']=lambda:self.provider.train_datasets('T0')
   ctx=StageContext(**kwargs)
   state_source=job.get('t0_state_source',source);sd=d if state_source==source else raw_checkpoint(state_source)
   assert sd['model_state_sha256']==d['model_state_sha256']
   mode=job['state_mode'];old_runner=not hasattr(self,'_save_recovery')
   if mode=='same_method_complete':
    assert sd['method_name']==self.method.name and sd.get('consolidation_complete') and sd['global_step']==9050
    self.method.load_state_dict(merged_state(sd,state_source))
    if job.get('lambda_mas') is not None:
     from remcil.training.checkpoint import state_sha256
     before_state=state_sha256(merged_state(sd,state_source))
     after_state=state_sha256(self.method.state_dict())
     assert before_state==after_state
     if job.get('reproduction_mode')=='local':
      accepted={'method_state_sha256':job['expected_local_method_state_hash'],'files':{source:{'sha256':job['expected_local_checkpoint_hash']}}}
     else:
      accepted=next(x for x in read(B/'revisions/isbi_v2_20261003/MAS_T0_AUDIT.json')['checks'] if x['seed']==job['seed'])
     assert after_state==accepted['method_state_sha256']
     restored_model_hash=model_state_sha256(model.state_dict())
     assert restored_model_hash==d['model_state_sha256']==job['expected_t0_hash']
     assert self.method.config.lambda_mas==job['lambda_mas']
     write(self.layout.root/'mas_strength_T0_acceptance.json',{'status':'PASS','checkpoint':source,'model_tensor_sha256':restored_model_hash,'method_state_sha256':after_state,'source_state_sha256':before_state,'lambda_mas_effective':self.method.config.lambda_mas,'before_T1_head_expansion':True,'source_consolidation_complete':True,'new_T0_updates':0,'new_T0_Omega_estimates':0})
   elif mode=='collected':
    st=merged_state(sd,state_source)['collected_states'][self.method.name];self.method.load_state_dict(st)
   elif mode=='historical_online':
    assert self.method.name in ['er','derpp'];assert sd['global_step']==9050
    self.method.load_state_dict(merged_state(sd,state_source))
   elif mode=='boundary':
    if not old_runner:
     before=model_state_sha256(model.state_dict())
     with isolated(model):self.method.on_stage_start(ctx);self.method.on_stage_end(ctx)
     assert before==model_state_sha256(model.state_dict())
   else:raise ValueError(mode)
   # Source RNG is restored after state extraction. Every new stage still resets
   # optimizer/scheduler in its own historical runner.
   restore_rng_state(d['rng_state'])
   if old_runner:
    st,ref=self._method_state_for_resume('T0')
    save_resume_checkpoint(str(self.layout.resume('T0')),model=model,spec=self.spec,current_stage='T0',model_init_seed=self.config.model_init_seed,head_init_seed=self.config.head_init_seed,optimizer=opt,scheduler=sched,rng_state=capture_rng_state(),epoch=self.config.epochs_per_stage,global_step=d['global_step'],method_name=self.method.name,method_state=st,method_state_ref=ref,protocol_path=self.protocol_path,run_provenance=self._identity)
   else:self._save_recovery(ctx,self.config.epochs_per_stage,self.layout.complete('T0'),complete=True)
   write(self.layout.root/'t0_adoption.json',{'source':source,'state_source':state_source,'state_mode':mode,'model_tensor_sha256':d['model_state_sha256'],'checkpoint_sha256':sha(source),'updates_here':0,'source_updates':d['global_step'],'physical_gpu':physical,'source_protocol_sha256':d['protocol_sha256'],'target_protocol_sha256':self.spec.protocol_sha256})
   if job.get('lambda_mas') is not None:
    assert read(self.layout.root/'t0_adoption.json')['checkpoint_sha256']==accepted['files'][source]['sha256']
   del d,sd,model,opt,sched,ctx;gc.collect();torch.cuda.empty_cache()
 r=Runner(p.spec,p.config,p.build_provider(),m,protocol_path=p.protocol_path,data_config=p.data)
 if job.get('preflight'):
  from itertools import islice
  from remcil.training.engine import mixed_train_epoch
  from remcil.training.stage_transition import prepare_model_for_stage
  from remcil.training.runtime import configure_runtime
  results=[]
  def rng_digest(obj):
   if torch.is_tensor(obj):return {'dtype':str(obj.dtype),'shape':list(obj.shape),'bytes':obj.cpu().numpy().tobytes().hex()}
   if isinstance(obj,dict):return {k:rng_digest(v) for k,v in obj.items()}
   if isinstance(obj,(list,tuple)):return [rng_digest(v) for v in obj]
   return obj
  for capture in [False,True]:
   configure_runtime(p.config)
   model=build_initial_model(p.config.model_config,p.spec.cumulative_head_size('T0'),p.config.model_init_seed,p.config.head_init_seed)
   prepare_model_for_stage(model,p.spec,'T0');model.to(r.device)
   opt=build_optimizer(model,p.config.optimizer);steps=len(r._build_loader('T0',0));sched=build_scheduler(opt,r._scheduler_config(steps))
   ctx=StageContext(p.spec,'T0',0,model,opt,sched,steps,p.config.epochs_per_stage,None,None,B/'preflight'/job['run_id'],r.device,lambda:r._estimation_loaders('T0'))
   if capture:m.on_stage_start(ctx)
   result=mixed_train_epoch(model,islice(r._build_loader('T0',0),2),opt,p.spec,scheduler=sched,stage='T0',extra_loss_fn=m.extra_loss if capture else None,post_step_fn=m.post_step if capture else None)
   results.append({'capture':capture,'model_tensor_sha256':model_state_sha256(model.state_dict()),'rng_sha256':hashlib.sha256(json.dumps(rng_digest(capture_rng_state()),sort_keys=True).encode()).hexdigest(),'updates':result.num_optimizer_steps})
   del model,opt,sched,ctx;gc.collect();torch.cuda.empty_cache()
  assert results[0]['model_tensor_sha256']==results[1]['model_tensor_sha256'],results
  assert results[0]['rng_sha256']==results[1]['rng_sha256'],results
  if 'si' in m.adapters:assert m.adapters['si'].stats['path_steps']==2
  write(B/'preflight'/job['run_id']/'verification.json',{'status':'COMPLETED','checks':results,'physical_gpu':physical,'assertions':['identical model after two real updates','identical Python/NumPy/torch CPU/CUDA RNG states','true SI path steps when applicable'],'formal_updates':0})
  return
 if job['kind'] in ('t0','native_t0'):
  from remcil.training.run_lock import RunDirectoryLock
  r._directory_lock=RunDirectoryLock(r.layout.root)
  with r._directory_lock:
   r._admit();r.layout.prepare();write(r.layout.root/'provenance.json',r._identity);write(r.layout.root/'environment.json',{**environment(),'physical_gpu':physical});write(r.layout.root/'resolved_config.json',{'run':r.config.to_dict(),'data':p.data,'method':m.describe()})
   result=r.run_stage('T0');assert result.optimizer_steps==job['expected_updates'][0]
   write(r.layout.root/'run_manifest.json',{'stages':[result.to_dict()],'protocol_snapshot':p.spec.to_dict(),'stage_anchors':{'T0':result.canonical_model_state_sha256}})
   write(r.layout.root/'status.json',{'status':'COMPLETED','physical_training':'T0 only','optimizer_steps':result.optimizer_steps})
 else:
  result=r.run();assert [s.optimizer_steps for s in result.stages]==job['expected_updates']
 write(r.layout.root/'gpu_identity.json',physical)
 write(r.layout.root/'verification.json',{'status':'COMPLETED','job':job['run_id'],'expected_updates':job['expected_updates'],'scope':job['kind'],'gpu':physical,'completion_basis':'all fixed-budget stages and final-checkpoint evaluations returned successfully'})

if __name__=='__main__':
 import argparse
 a=argparse.ArgumentParser();a.add_argument('job');a.add_argument('--prepare',action='store_true');q=a.parse_args();j=read(q.job)
 sys.path.insert(0,str(Path(j['code'])/'src'))
 launch(j,q.prepare)
