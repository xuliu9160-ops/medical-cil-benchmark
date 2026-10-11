"""Single D-MAS sequence. Original MAS math, explicit dev-only lifecycle."""
from common import *
import fcntl,traceback,subprocess
from remcil.training.runner import ContinualRunner,StageContext
from remcil.methods.mas import MAS,MASConfig
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.config import SchedulerConfig
from remcil.training.checkpoint import save_canonical_checkpoint
from remcil.training.rng import restore_rng_state,capture_rng_state
from remcil.regularization import estimate
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions

def status(**kw):
 old=read(N/'completion.json');old.update(utc=utc(),**kw);write(N/'completion.json',old)
def finite(vals):return bool(torch.stack([torch.isfinite(x).all() for x in vals]).all())

class AuditedMAS(MAS):
 def on_stage_start(self,ctx):
  assert all(x.requires_grad for x in ctx.model.parameters())
  super().on_stage_start(ctx);self.ctx=ctx;self.tick=time.monotonic();self.initial_step=ctx.scheduler.current_step
  if self._active_entry:
   latest=self.state.latest;active=self._active_entry
   assert active.anchor.model_state_sha256==latest.anchor.model_state_sha256
   checks={}
   if ctx.scheduler.current_step==0:assert not ctx.optimizer.state,'New stage must use fresh Adam state'
   for name,w in ctx.model.named_parameters():
    a=active.anchor.values[name];om=active.importance.values[name];assert a.shape==om.shape
    # New head suffix absent from historical map, hence initially unpenalized.
    assert w.shape==a.shape or (name in a_head(active) and w.shape[0]>a.shape[0])
    if ctx.scheduler.current_step==0:
     prefix=w[:a.shape[0]] if w.shape!=a.shape else w
     assert torch.equal(prefix.detach(),a),name
    checks[name]={'anchor_shape':list(a.shape),'live_shape':list(w.shape)}
   write(N/f'evidence/{ctx.stage}_active_state.json',dict(stages=list(self.state.stages),latest_anchor=latest.anchor.model_state_sha256,shapes=checks,history_archive_bytes=self.state.num_bytes,necessary_anchor_omega_bytes=active.anchor.num_bytes+active.importance.num_bytes))
 def extra_loss(self,model,current):
  x=super().extra_loss(model,current)
  if not torch.isfinite(current.total) or x is None or not torch.isfinite(x):raise FloatingPointError('MAS/current loss missing or nonfinite')
  self.last_extra=float(x.detach());self.last_current=current.detached_total
  return x
 def post_step(self,model,current):
  if not finite(list(model.parameters())+[p.grad for p in model.parameters() if p.grad is not None]):raise FloatingPointError('Nonfinite parameters/gradients')
  step=self.ctx.scheduler.current_step+1
  write(N/"outputs/last_completed_update.json",dict(stage=self.ctx.stage,step=step,utc=utc()))
  if step%25==0 or step<=2:
   elapsed=time.monotonic()-self.tick;sec=elapsed/max(1,step-self.initial_step)
   ev=dict(stage=self.ctx.stage,step=step,current_loss=self.last_current,mas_loss=self.last_extra,ratio=self.last_extra/self.last_current if self.last_current else None,lr=self.ctx.scheduler.get_last_lr(),seconds_per_update=sec,remaining_train_seconds=(6040-step)*sec,peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
   append(N/'outputs/train_steps.jsonl',ev);status(status='TRAINING',stage=self.ctx.stage,step=step,estimated_remaining_stage_training_seconds=ev['remaining_train_seconds'],new_updates_completed=6040*(STAGES.index(self.ctx.stage)-1)+step)
 def on_stage_end(self,ctx):
  assert ctx.stage not in self.state.stages,'Never consolidate completed stage twice'
  before=model_state_sha256(ctx.model.state_dict());t=time.monotonic();status(status='ESTIMATING_OMEGA',stage=ctx.stage,omega_source=None,omega_samples_completed_current_source=0)
  super().on_stage_end(ctx)
  after=model_state_sha256(ctx.model.state_dict());assert before==after
  counts=dict(zip(SOURCES,COUNTS[ctx.stage]));assert self.stats['omega_samples'][ctx.stage]==counts;assert self.stats['omega_forwards'][ctx.stage]==counts
  entry=self.state.latest;stats={}
  for name,x in entry.importance.values.items():
   assert torch.isfinite(x).all() and (x>=0).all()
   stats[name]=dict(shape=list(x.shape),mean=float(x.double().mean()),max=float(x.max()),min=float(x.min()),nonzero=int(torch.count_nonzero(x)),numel=x.numel())
  write(N/f'evidence/{ctx.stage}_omega.json',dict(passed=True,seconds=time.monotonic()-t,counts=counts,source_weights={s:ctx.spec.source_sampling.weight(s) for s in SOURCES},model_before=before,model_after=after,anchor_hash=entry.anchor.model_state_sha256,importance_hash=state_sha256(dict(entry.importance.values)),modules=stats,archive_state_bytes=self.state.num_bytes,peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,partial_statistics_reused=False))
  status(omega_stages_completed=list(self.state.stages))
def a_head(entry):return entry.anchor.head_parameter_names

class Runner(ContinualRunner):
 def _admit(self):
  if self._admitted:return
  verify_freeze();super()._admit()
  self._identity=dict(run_id='D-MAS',freeze_sha256=sha(N/'freeze.json'),source_t0_sha256=read(N/'freeze.json')['source_t0_sha256'],scope='D-MAS dev-only',model_seed=2027)
  path=self.layout.root/'provenance.json'
  if path.exists():assert read(path)==self._identity
  else:write(path,self._identity)
 def _check_checkpoint_identity(self,loaded):
  assert loaded.run_provenance==self._identity,'D-MAS immutable identity mismatch'
 def _load_stage_start_model(self,stage,**kwargs):
  m,path,h=super()._load_stage_start_model(stage,**kwargs)
  # load_for_stage expands deterministically; explicitly verify every old tensor prefix.
  if stage!='T0':
   prev=load_checkpoint(path,self.spec).model.state_dict()
   for k,x in prev.items():
    y=m.state_dict()[k];assert torch.equal(x,y[:x.shape[0]] if x.shape!=y.shape else y),k
   write(N/f'evidence/{stage}_pretransition.json',dict(old_model_hash=h,all_old_prefixes_equal=True,head_size=m.head.num_classes,head_seed=2027))
  return m,path,h
 def _estimation_loaders(self,stage):
  loaders=super()._estimation_loaders(stage)
  def stream(source,loader):
   start=time.monotonic();total=COUNTS[stage][SOURCES.index(source)]
   def progress(n):
    sec=time.monotonic()-start
    status(status='ESTIMATING_OMEGA',stage=stage,omega_source=source,omega_samples_completed_current_source=n,omega_source_total=total,samples_per_second=n/sec,remaining_source_seconds=(total-n)*sec/n)
   estimate.PROGRESS_CALLBACK=progress
   for batch in loader:yield batch
   estimate.PROGRESS_CALLBACK=None
   append(N/'outputs/omega_source_costs.jsonl',dict(stage=stage,source=source,samples=total,seconds=time.monotonic()-start))
  return {s:stream(s,loaders[s]) for s in self.spec.source_names}
 def run_stage(self,stage,**kwargs):
  assert stage in STAGES[1:]
  path=self.layout.complete(stage) if self.layout.complete(stage).exists() else self.layout.resume(stage)
  if path.exists():
   q=load_checkpoint(path,self.spec)
   assert q.epoch*604==q.global_step and q.scheduler_state['total_steps']==6040
   last=read(N/'outputs/last_completed_update.json') if (N/'outputs/last_completed_update.json').exists() else {}
   discarded=max(0,last.get('step',0)-q.global_step) if last.get('stage')==stage else 0
   append(N/'outputs/recovery.jsonl',dict(discarded_completed_updates=discarded,stage=stage,path=str(path),epoch=q.epoch,global_step=q.global_step,consolidation_complete=q.consolidation_complete,policy='epoch-boundary resume; incomplete Omega restarts; no automatic duplicate accumulation'))
   del q
  result=super().run_stage(stage,**kwargs)
  assert result.optimizer_steps==6040 and result.steps_per_epoch==604 and result.epochs==10
  return result
 def _build_loader(self,stage,epoch):
  loader=super()._build_loader(stage,epoch);assert len(loader)==604;return loader
 def _record_progress(self,phase,stage,epoch,global_step,**details):
  super()._record_progress(phase,stage,epoch,global_step,**details)
  ev=dict(phase=phase,stage=stage,epoch=epoch,global_step=global_step,**details)
  append(N/'outputs/lifecycle.jsonl',ev)
  if phase=='epoch_complete':
   assert global_step==epoch*604
   append(N/'outputs/epoch_costs.jsonl',ev)
  status(status=phase.upper(),stage=stage,epoch=epoch,step=global_step)
 def _save_recovery(self,ctx,epoch,path,*,complete):
  start=time.monotonic();super()._save_recovery(ctx,epoch,path,complete=complete)
  append(N/'outputs/checkpoint_costs.jsonl',dict(stage=ctx.stage,epoch=epoch,complete=complete,path=str(path),sha256=sha(path),seconds=time.monotonic()-start,loader_order=dict(base_seed=2027,next_epoch=epoch,formula='epoch_order_seed(base_seed, epoch)',boundary_only=True)))
 def _evaluate_dev(self,model,stage):
  start=time.monotonic();result=super()._evaluate_dev(model,stage)
  details=read(self.layout.root/f'metrics/dev_{stage}_per_class.json');write(N/f'outputs/metrics/{stage}.json',metrics(details,stage))
  append(N/'outputs/eval_costs.jsonl',dict(stage=stage,seconds=time.monotonic()-start));return result

def bootstrap(r):
 r._admit();r.layout.prepare()
 if r.layout.complete('T0').exists():
  q=load_checkpoint(r.layout.complete('T0'),r.spec);r._check_checkpoint_identity(q)
  assert q.consolidation_complete and q.model_state_sha256=='5aed0bd195c36bad0f924f180ef5152792ea98000258b402b3d794cd032dc4e0'
  r.method.load_state_dict(q.method_state);assert r.method.state.stages==('T0',);return
 start=time.monotonic();q=load_checkpoint(P/'outputs/t0/dino/complete.pt',r.spec);m=q.model.to(r.device)
 assert m.head.num_classes==6 and all(x.requires_grad for x in m.parameters())
 opt=build_optimizer(m,r.config.optimizer);sched=build_scheduler(opt,SchedulerConfig(total_steps=9050,warmup_steps=905,min_lr_ratio=.1));q.restore_runtime(opt,sched)
 r._evaluate_dev(m,'T0');new=read(N/'outputs/metrics/T0.json');old=read(P/'outputs/t0/dino/dev_metrics.json')['per_source_per_class'];diff=[]
 for a in new['details']:
  b=next(x for x in old if (x['source'],x['class_id'])==(a['source'],a['class_id']))
  assert (a['positive'],a['negative'])==(b['positive'],b['negative'])
  for k in ['AP','AUROC']:
   d=None if a[k] is None else a[k]-b[k];assert (a[k] is None)==(b[k] is None)
   diff.append(dict(source=a['source'],class_id=a['class_id'],metric=k,delta=d))
 maximum=max(abs(x['delta']) for x in diff if x['delta'] is not None)
 write(N/'evidence/native_t0_dev.json',dict(differences=diff,max_abs=maximum,predeclared_diagnostic_stop_threshold=1e-5,passed=maximum<=1e-5))
 assert maximum<=1e-5,'T0 dev mismatch: diagnose before Omega/training; do not loosen threshold'
 ctx=StageContext(spec=r.spec,stage='T0',stage_index=0,model=m,optimizer=opt,scheduler=sched,steps_per_epoch=905,epochs=10,source_checkpoint_path=str(P/'outputs/t0/dino/complete.pt'),source_model_state_sha256=q.model_state_sha256,output_dir=r.layout.root,device=r.device,estimation_loader_factory=lambda:r._estimation_loaders('T0'))
 r.method.on_stage_end(ctx);r._save_recovery(ctx,10,r.layout.complete('T0'),complete=True)
 save_canonical_checkpoint(r.layout.canonical('T0'),model=m,spec=r.spec,current_stage='T0',model_init_seed=2027,head_init_seed=2027,method_name='mas',protocol_path=r.protocol_path,run_provenance=r._identity)
 # Real saved external Omega/anchor state must round-trip, with no new T0 training.
 qq=load_checkpoint(r.layout.complete('T0'),r.spec);assert qq.model_state_sha256==q.model_state_sha256
 method=MAS(MASConfig());method.load_state_dict(qq.method_state);assert state_sha256(method.checkpoint_state_dict())==state_sha256(r.method.checkpoint_state_dict())
 write(N/'evidence/t0_boundary_reload.json',dict(passed=True,new_T0_optimizer_updates=0,T0_training_owner=str(P),Omega_owner=str(N),full_state_path=str(r.layout.complete('T0')),sha256=sha(r.layout.complete('T0')),method_state_ref=qq.method_state_ref,seconds=time.monotonic()-start))
 del qq,q,m,opt,sched,ctx,method;torch.cuda.empty_cache()

def main():
 lock=(N/'outputs/worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if read(N/'completion.json')['status']=='COMPLETE':print('Already complete');return
 runtime();f=verify_freeze();assert torch.cuda.is_available() and torch.cuda.device_count()==1
 t=time.monotonic();probe=torch.arange(256,device='cuda',dtype=torch.float32);assert float((probe*probe).sum())==5559680.;torch.cuda.synchronize();del probe
 device=dict(uuid=os.environ['CUDA_VISIBLE_DEVICES'],visible_mapping='cuda:0',name=torch.cuda.get_device_name(0),capability=list(torch.cuda.get_device_capability(0)),utc=utc())
 append(N/'outputs/device_sessions.jsonl',device);torch.cuda.reset_peak_memory_stats()
 p=plan();r=Runner(p.spec,p.config,p.build_provider(),AuditedMAS(MASConfig(lambda_mas=1.0)),p.protocol_path,p.data)
 try:
  bootstrap(r)
  for stage in STAGES[1:]:
   if (N/f'outputs/metrics/{stage}.json').exists() and r.layout.complete(stage).exists():continue
   start=time.monotonic();r.run_stage(stage);write(N/f'evidence/{stage}_completion.json',dict(stage=stage,updates=6040,epochs=10,seconds_this_attempt=time.monotonic()-start,complete_sha256=sha(r.layout.complete(stage)),canonical_sha256=sha(r.layout.canonical(stage)),peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_gpu_reserved=torch.cuda.max_memory_reserved(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
   status(training_stages_completed=[s for s in STAGES[1:] if r.layout.complete(s).exists()])
  status(status='COMPLETE',new_updates_completed=18120,omega_stages_completed=STAGES,training_stages_completed=STAGES[1:],missing=[],exit_code=0)
 except BaseException as e:
  append(N/'outputs/failures.jsonl',dict(error=repr(e),traceback=traceback.format_exc(),device=device))
  status(status='FAILED',error=repr(e),exit_code=1);raise
 finally:append(N/'outputs/process_costs.jsonl',dict(seconds=time.monotonic()-t,device=device,status=read(N/'completion.json')['status']))
if __name__=='__main__':main()
