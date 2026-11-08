"""Single-card, dev-only formal runner and separate sealed test entry."""
from common import *
import fcntl,traceback,gc,resource,shutil
import torch,numpy as np
from remcil.training.runner import ContinualRunner,StageContext
from remcil.methods.mas import MAS,MASConfig
from remcil.training.checkpoint import load_checkpoint,load_for_stage,save_canonical_checkpoint,model_state_sha256,state_sha256
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.rng import restore_rng_state,capture_rng_state
from remcil.regularization import estimate
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions
from dino_init import initialize
from run_artifacts import inherit_t0_report,publish_manifest

def emit(root,**kw):
 old=read(root/'status.json') if (root/'status.json').exists() else {};old.update(utc=utc(),**kw);write(root/'status.json',old)
def finite(vs):return bool(torch.stack([torch.isfinite(x).all() for x in vs]).all())
class AuditedMAS(MAS):
 def on_stage_start(self,ctx):
  assert all(x.requires_grad for x in ctx.model.parameters());super().on_stage_start(ctx)
  self.ctx=ctx;self.tick=time.monotonic();self.initial_step=ctx.scheduler.current_step
  self.degenerate={s:0 for s in SOURCES};self.valid={s:0 for s in SOURCES};self.exposure={s:0 for s in SOURCES}
  self.order_hashers={s:hashlib.sha256() for s in SOURCES}
  if self._active_entry:
   active=self._active_entry;assert active.anchor.model_state_sha256==self.state.latest.anchor.model_state_sha256
   if ctx.scheduler.current_step==0:
    assert not ctx.optimizer.state
    for name,w in ctx.model.named_parameters():
     a=active.anchor.values[name];om=active.importance.values[name]
     assert a.shape==om.shape;assert w.shape==a.shape or name in active.anchor.head_parameter_names
     assert torch.equal((w[:a.shape[0]] if w.shape!=a.shape else w).detach(),a),name
   write(ctx.output_dir/f'evidence/{ctx.stage}_active.json',dict(stages=list(self.state.stages),lambda_actual=self.config.lambda_mas,anchor_hash=active.anchor.model_state_sha256,omega_tensor_hash=state_sha256(dict(active.importance.values)),archive_state_bytes=self.state.num_bytes))
 def extra_loss(self,model,current):
  x=super().extra_loss(model,current)
  assert torch.isfinite(current.total) and (x is None or torch.isfinite(x))
  self.last_extra=None if x is None else float(x.detach());self.last_current=current.detached_total
  return x
 def post_step(self,model,current):
  if not finite(list(model.parameters())+[p.grad for p in model.parameters() if p.grad is not None]):raise FloatingPointError('Nonfinite parameter or gradient')
  for s in current.per_source:
   self.degenerate[s.source]+=int(s.degenerate);self.valid[s.source]+=s.num_valid_labels;self.exposure[s.source]+=s.batch_size
   self.order_hashers[s.source].update(json.dumps(list(current.batch.get(s.source).provenance.sample_id),separators=(',',':')).encode())
  step=self.ctx.scheduler.current_step+1;root=self.ctx.output_dir
  write(root/'last_completed_update.json',dict(stage=self.ctx.stage,step=step,utc=utc()))
  if step<=2 or step%25==0:
   sec=(time.monotonic()-self.tick)/max(1,step-self.initial_step)
   ev=dict(stage=self.ctx.stage,step=step,lambda_actual=self.config.lambda_mas,current_loss=self.last_current,mas_loss=self.last_extra,seconds_per_update=sec,remaining_train_seconds=(self.ctx.steps_per_epoch*10-step)*sec,zero_source_steps=dict(self.degenerate),effective_label_exposures=dict(self.valid),sample_exposures=dict(self.exposure),peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_gpu_reserved=torch.cuda.max_memory_reserved(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
   append(root/'train_steps.jsonl',ev);emit(root,status='TRAINING',**ev);print(json.dumps(ev),flush=True)
 def on_epoch_end(self,ctx,epoch):
  append(ctx.output_dir/'effective_supervision.jsonl',dict(stage=ctx.stage,epoch=epoch+1,zero_source_steps=dict(self.degenerate),valid_label_exposures=dict(self.valid),sample_exposures=dict(self.exposure),actual_epoch_sample_order_sha256={s:h.hexdigest() for s,h in self.order_hashers.items()},scope='counts this process cumulative; order hashes this epoch'))
  self.order_hashers={s:hashlib.sha256() for s in SOURCES}
 def on_stage_end(self,ctx):
  assert ctx.stage not in self.state.stages
  before=model_state_sha256(ctx.model.state_dict());start=time.monotonic();super().on_stage_end(ctx)
  assert model_state_sha256(ctx.model.state_dict())==before
  counts=dict(zip(SOURCES,COUNTS[ctx.stage]));assert self.stats['omega_samples'][ctx.stage]==self.stats['omega_forwards'][ctx.stage]==counts
  for x in self.state.latest.importance.values.values():assert torch.isfinite(x).all() and (x>=0).all()
  assert self.state.latest.anchor.model_state_sha256==before
  write(ctx.output_dir/f'evidence/{ctx.stage}_omega.json',dict(passed=True,seconds=time.monotonic()-start,terminal=ctx.stage=='T3',counts=counts,model_hash=before,omega_hash=state_sha256(dict(self.state.latest.importance.values)),state_stages=list(self.state.stages),source_weights={s:.5 for s in SOURCES},labels_used=False,partial_statistics_reused=False))

class Runner(ContinualRunner):
 def __init__(self,run):
  p=plan(run);self.raw=config(run);self.run_id=run
  super().__init__(p.spec,p.config,p.build_provider(),AuditedMAS(MASConfig(self.raw['method']['lambda_mas'])),p.protocol_path,p.data)
 def _admit(self):
  if self._admitted:return
  verify_freeze();super()._admit()
  self._identity={'run_id':self.run_id,'freeze_sha256':sha(N/'freeze.json'),'config_sha256':sha(N/f'configs/{self.run_id}.json'),'seed':self.config.model_init_seed,'lambda_mas':self.method.config.lambda_mas,'scope':'MIDL2027_dev_only'}
  path=self.layout.root/'provenance.json'
  if path.exists():assert read(path)==self._identity
  else:write(path,self._identity)
  write(self.layout.root/'evidence/runtime_imports.json',dict(worker_file=__file__,dino_init_file=sys.modules['dino_init'].__file__,mas_file=sys.modules['remcil.methods.mas'].__file__,runner_file=sys.modules['remcil.training.runner'].__file__,seed=self.config.model_init_seed,data_seed=self.config.base_data_order_seed,lambda_actual=self.method.config.lambda_mas))
  print(json.dumps({'run_id':self.run_id,'seed':self.config.model_init_seed,'lambda_actual':self.method.config.lambda_mas,'module':__file__}),flush=True)
 def _check_checkpoint_identity(self,loaded):assert loaded.run_provenance==self._identity,'immutable run identity mismatch'
 def _load_stage_start_model(self,stage,**kwargs):
  if stage=='T0':
   model,table=initialize(self.config.model_config,self.raw['_initialization'],self.config.model_init_seed,self.config.head_init_seed)
   write(self.layout.root/'evidence/initialization.json',dict(seed=self.config.model_init_seed,head_seed=self.config.head_init_seed,data_seed=self.config.base_data_order_seed,lambda_actual=self.method.config.lambda_mas,initial_model_hash=model_state_sha256(model.state_dict()),mapping=table,ln_epsilon=self.config.model_config.encoder.layer_norm_eps))
   return model,None,None
  m,path,h=super()._load_stage_start_model(stage,**kwargs)
  prev=load_checkpoint(path,self.spec).model.state_dict()
  for k,v in prev.items():
   w=m.state_dict()[k];assert torch.equal(v,w[:v.shape[0]] if v.shape!=w.shape else w),k
  write(self.layout.root/f'evidence/{stage}_expansion.json',dict(old_model_hash=h,all_prefixes_equal=True,new_model_hash=model_state_sha256(m.state_dict()),head_seed=self.config.head_init_seed,head_size=m.head.num_classes))
  return m,path,h
 def _build_loader(self,stage,epoch):
  loader=super()._build_loader(stage,epoch);assert len(loader)==(905 if stage=='T0' else 604)
  return loader
 def _estimation_loaders(self,stage):
  loaders=super()._estimation_loaders(stage)
  def stream(source,loader):
   start=time.monotonic();total=COUNTS[stage][SOURCES.index(source)]
   def progress(n):emit(self.layout.root,status='ESTIMATING_OMEGA',stage=stage,source=source,samples=n,total=total,seconds=time.monotonic()-start)
   estimate.PROGRESS_CALLBACK=progress
   yield from loader
   estimate.PROGRESS_CALLBACK=None
   append(self.layout.root/'omega_source_costs.jsonl',dict(stage=stage,source=source,samples=total,seconds=time.monotonic()-start))
  return {s:stream(s,loaders[s]) for s in SOURCES}
 def _record_progress(self,phase,stage,epoch,global_step,**details):
  super()._record_progress(phase,stage,epoch,global_step,**details)
  if phase=='training' and epoch==0 and global_step==0 and not self.layout.resume(stage).exists() and not self.layout.complete(stage).exists():
   # A first-epoch OOM must have an explicit full boundary, not only a seed recipe.
   self._save_recovery(self.method.ctx,0,self.layout.resume(stage),complete=False)
  append(self.layout.root/'lifecycle.jsonl',dict(phase=phase,stage=stage,epoch=epoch,step=global_step,**details))
  emit(self.layout.root,status=phase.upper(),stage=stage,epoch=epoch,step=global_step)
 def _save_recovery(self,ctx,epoch,path,*,complete):
  start=time.monotonic();super()._save_recovery(ctx,epoch,path,complete=complete)
  append(self.layout.root/'checkpoint_costs.jsonl',dict(stage=ctx.stage,epoch=epoch,complete=complete,path=str(path),file_sha256=sha(path),seconds=time.monotonic()-start,loader_seed=self.config.base_data_order_seed,next_epoch=epoch,boundary='complete epoch; deterministic epoch_order_seed'))
 def _evaluate_dev(self,model,stage):
  start=time.monotonic();r=super()._evaluate_dev(model,stage);append(self.layout.root/'eval_costs.jsonl',dict(split='dev',stage=stage,seconds=time.monotonic()-start));return r
 def run_stage(self,stage,**kw):
  path=self.layout.complete(stage) if self.layout.complete(stage).exists() else self.layout.resume(stage)
  if path.exists():
   q=load_checkpoint(path,self.spec);n=905 if stage=='T0' else 604
   assert q.epoch*n==q.global_step and q.scheduler_state['total_steps']==n*10
   last=read(self.layout.root/'last_completed_update.json') if (self.layout.root/'last_completed_update.json').exists() else {}
   append(self.layout.root/'recovery.jsonl',dict(stage=stage,path=str(path),discarded_updates=max(0,last.get('step',0)-q.global_step) if last.get('stage')==stage else 0,consolidation_complete=q.consolidation_complete,epoch=q.epoch,accepted_boundary=True));del q
  t=time.monotonic();result=super().run_stage(stage,**kw);n=905 if stage=='T0' else 604
  assert result.optimizer_steps==n*10 and result.steps_per_epoch==n
  write(self.layout.root/f'evidence/{stage}_complete.json',dict(stage=stage,updates=n*10,seconds_this_attempt=time.monotonic()-t,complete_sha256=sha(self.layout.complete(stage)),canonical_sha256=sha(self.layout.canonical(stage)),peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_gpu_reserved=torch.cuda.max_memory_reserved(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  return result

def import_t0(r,source):
 r._admit();r.layout.prepare()
 if r.layout.complete('T0').exists():
  q=load_checkpoint(r.layout.complete('T0'),r.spec);r._check_checkpoint_identity(q);assert q.consolidation_complete
  inherit_t0_report(r,source);return
 path=source/'checkpoints/complete_T0.pt'
 if source==M/'outputs/D-MAS':assert sha(path)==read(N/'asset_catalog.json')['assets'][str(path)]['sha256']
 else:
  assert read(source/'dev_complete.json')['freeze_sha256']==sha(N/'freeze.json')
  assert sha(path)==read(source/'evidence/T0_complete.json')['complete_sha256']
 q=load_checkpoint(path,r.spec)
 assert q.consolidation_complete and q.global_step==9050 and q.epoch==10
 r.method.load_state_dict(q.method_state);assert r.method.state.stages==('T0',)
 m=q.model.to(r.device);m.requires_grad_(True);opt=build_optimizer(m,r.config.optimizer);sched=build_scheduler(opt,r._scheduler_config(905));q.restore_runtime(opt,sched)
 ctx=StageContext(spec=r.spec,stage='T0',stage_index=0,model=m,optimizer=opt,scheduler=sched,steps_per_epoch=905,epochs=10,source_checkpoint_path=str(source/'checkpoints/complete_T0.pt'),source_model_state_sha256=q.model_state_sha256,output_dir=r.layout.root,device=r.device,estimation_loader_factory=lambda:r._estimation_loaders('T0'))
 rng_hash=state_sha256(capture_rng_state());r._save_recovery(ctx,10,r.layout.complete('T0'),complete=True)
 save_canonical_checkpoint(r.layout.canonical('T0'),model=m,spec=r.spec,current_stage='T0',model_init_seed=r.config.model_init_seed,head_init_seed=r.config.head_init_seed,method_name='mas',protocol_path=r.protocol_path,run_provenance=r._identity)
 for folder,pattern in [('metrics','dev_T0*'),('predictions','dev_T0*')]:
  (r.layout.root/folder).mkdir(exist_ok=True)
  for p in (source/folder).glob(pattern):shutil.copyfile(p,r.layout.root/folder/p.name)
 write(r.layout.root/'evidence/fork.json',dict(source=str(source),source_complete_sha256=sha(source/'checkpoints/complete_T0.pt'),model_hash=q.model_state_sha256,method_state_hash=state_sha256(q.method_state),rng_hash=rng_hash,new_T0_updates=0,new_T0_omega=0,lambda_actual=r.method.config.lambda_mas))
 inherit_t0_report(r,source)
 del q,m,opt,sched,ctx;gc.collect();torch.cuda.empty_cache()

def train(run):
 r=Runner(run);runtime(plan(run));root=r.layout.root;root.mkdir(parents=True,exist_ok=True)
 lock=(root/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (root/'dev_complete.json').exists():
  verify_freeze();publish_manifest(r);return
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 verify_freeze();torch.cuda.reset_peak_memory_stats();r._admit()
 meta=r.raw['_midl'];start=time.monotonic()
 if not meta['t0_only']:
  source=runroot(meta['t0_id'])
  import_t0(r,source)
 stages=['T0'] if meta['t0_only'] else STAGES[1:]
 for st in stages:
  if (root/f'evidence/{st}_complete.json').exists() and r.layout.complete(st).exists() and (root/f'metrics/dev_{st}_per_class.json').exists():continue
  r.run_stage(st)
 publish_manifest(r)
 write(root/'dev_complete.json',dict(status='DEV_COMPLETE',utc=utc(),run_id=run,stages=stages,freeze_sha256=sha(N/'freeze.json'),updates=9050 if meta['t0_only'] else 18120,seconds_this_process=time.monotonic()-start,gpu_uuid=os.environ['CUDA_VISIBLE_DEVICES']))
 emit(root,status='DEV_COMPLETE');print('DEV_COMPLETE',run,flush=True)

def test(run):
 row=next(x for x in matrix() if x['run_id']==run);seal_check(row['order']);p=plan(run);runtime(p);verify_freeze()
 root=runroot(run);root.mkdir(parents=True,exist_ok=True)
 lock=(root/'test.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (root/'test_complete.json').exists():return
 provider=p.build_provider();provider.midl_test_authorized=True
 src=M/'outputs/D-MAS' if row['sequence_reused'] else root
 write(root/'test_started.json',dict(utc=utc(),seal_sha256=sha(N/f'outputs/seals/{row["order"]}.json')))
 for st in STAGES:
  if (root/f'evidence/test_{st}.json').exists():continue
  start=time.monotonic();path=src/f'checkpoints/canonical_{st}.pt'
  if row['sequence_reused']:assert sha(path)==read(N/'asset_catalog.json')['assets'][str(path)]['sha256']
  q=load_checkpoint(path,p.spec);m=q.model.cuda();m.requires_grad_(False)
  preds=collect_stage_predictions(m,p.spec,provider.eval_loaders(st),st)
  details=save_predictions(preds,p.spec,root/f'predictions/test_{st}.parquet','test');write(root/f'metrics/test_{st}_per_class.json',details)
  provider.assert_quarantine_within_budget()
  write(root/f'evidence/test_{st}.json',dict(utc=utc(),seconds=time.monotonic()-start,checkpoint_path=str(src/f'checkpoints/canonical_{st}.pt'),checkpoint_sha256=sha(src/f'checkpoints/canonical_{st}.pt'),prediction_sha256=sha(root/f'predictions/test_{st}.parquet')))
  del q,m,preds;gc.collect();torch.cuda.empty_cache()
 write(root/'test_complete.json',dict(status='TEST_COMPLETE',utc=utc(),stages=STAGES))

if __name__=='__main__':
 mode,run=sys.argv[1:];root=runroot(run);start=time.monotonic()
 try:
  if mode=='train':train(run)
  elif mode=='test':test(run)
  else:raise ValueError(mode)
 except BaseException as e:
  append(root/'failures.jsonl',dict(mode=mode,error=repr(e),traceback=traceback.format_exc()));emit(root,status='TECHNICAL_FAILURE',error=repr(e));raise
 finally:append(root/'process_costs.jsonl',dict(mode=mode,seconds=time.monotonic()-start,gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
