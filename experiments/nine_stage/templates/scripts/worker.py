"""Finite single-GPU stage worker; test cannot open before the global dev seal."""
from common import *
import dataclasses,fcntl,traceback,gc,resource,shutil
import torch
from remcil.training.runner import ContinualRunner,StageContext
from remcil.methods.mas import MAS,MASConfig
from remcil.methods.si import SI
from remcil.methods.additional_common import config_for
from remcil.methods.lwf import LwF,LwFConfig
from remcil.methods.vanilla import Vanilla
from remcil.training.checkpoint import load_checkpoint,save_canonical_checkpoint,model_state_sha256,state_sha256
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.rng import restore_rng_state,capture_rng_state
from remcil.models.factory import build_initial_model
from remcil.regularization import estimate
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions

def emit(r,**kw):
 old=read(r/'status.json') if (r/'status.json').exists() else {};write(r/'status.json',{**old,'utc':utc(),**kw})
class YieldToMainline(Exception):pass

def layer_summaries(values,stage,kind,old_width):
 groups={}
 for name,v in values.items():
  layer='.'.join(name.split('.')[:3]) if 'blocks' in name or 'layers' in name else '.'.join(name.split('.')[:2])
  pieces=[('all',v)]
  if name.startswith('head.') and v.ndim and v.shape[0]==2*(STAGES.index(stage)+1):pieces += [('old',v[:old_width]),('new',v[old_width:])]
  for coordinates,t in pieces:
   key=(layer,coordinates);g=groups.setdefault(key,{'sum':0.,'abs_sum':0.,'squared_sum':0.,'parameter_count':0,'max_abs':0.})
   if not t.numel():continue
   d=t.detach().double();g['sum']+=float(d.sum());g['abs_sum']+=float(d.abs().sum());g['squared_sum']+=float(d.square().sum());g['parameter_count']+=t.numel();g['max_abs']=max(g['max_abs'],float(d.abs().max()))
 return [dict(stage=stage,kind=kind,layer=k[0],coordinates=k[1],**v,mean=v['sum']/v['parameter_count'] if v['parameter_count'] else None) for k,v in groups.items()]

class AuditMixin:
 def on_stage_start(self,ctx):
  rng=capture_rng_state();super().on_stage_start(ctx);restore_rng_state(rng)
  self.ctx=ctx;self.tick=time.monotonic();self.initial_step=ctx.scheduler.current_step;self.reset_epoch()
  info=dict(stage=ctx.stage,method=self.name,scheduler_step=ctx.scheduler.current_step,head_size=ctx.model.head.num_classes,rng_hash=state_sha256(capture_rng_state()))
  if self.name=='lwf':info.update(teacher_stage=self.stats['teacher_stage'],teacher_model_hash=self._teacher_fingerprint,teacher_path=ctx.source_checkpoint_path,teacher_file_hash=sha(ctx.source_checkpoint_path) if ctx.source_checkpoint_path else None,empty_teacher_legal=ctx.is_first_stage)
  if self.name=='mas':info.update(accumulated_stages=list(self.state.stages),anchor_hash=self._active_entry.anchor.model_state_sha256 if self._active_entry else None)
  if self.name=='si':info.update(path_steps=self.stats.get('path_steps',0),active_stage=self.active_stage)
  append(ctx.output_dir/'transitions.jsonl',info)
 def reset_epoch(self):
  self.exposures={s:0 for s in SOURCES};self.zero={s:0 for s in SOURCES};self.tail={s:{} for s in SOURCES};self.order={s:hashlib.sha256() for s in SOURCES};self.epoch_steps=0
 def extra_loss(self,model,current):
  extra=super().extra_loss(model,current)
  if not torch.isfinite(current.total) or extra is not None and not torch.isfinite(extra):raise FloatingPointError('nonfinite BCE or method loss')
  self.last_bce=current.detached_total;self.last_extra=float(extra.detach()) if extra is not None else None
  return extra
 def post_step(self,model,current):
  super().post_step(model,current);self.epoch_steps+=1
  for s in current.per_source:
   self.exposures[s.source]+=s.batch_size;self.zero[s.source]+=int(s.degenerate);key=str(s.batch_size);self.tail[s.source][key]=self.tail[s.source].get(key,0)+1
   self.order[s.source].update(json.dumps(list(current.batch.get(s.source).provenance.sample_id),separators=(',',':')).encode())
  step=self.ctx.scheduler.current_step+1
  if step<=3 or step%25==0:
   if step%100==0 and not all(torch.isfinite(p).all() for p in model.parameters()):raise FloatingPointError('nonfinite model parameters')
   ev=dict(stage=self.ctx.stage,step=step,epoch_batch=self.epoch_steps,BCE=self.last_bce,weighted_method_loss=self.last_extra,source_losses={s.source:s.weighted_loss for s in current.per_source},source_zero_masks=dict(self.zero),seconds_per_update=(time.monotonic()-self.tick)/max(1,step-self.initial_step),peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_gpu_reserved=torch.cuda.max_memory_reserved(),pid=os.getpid(),method=self.name)
   if self.name=='lwf':ev['KD_by_source']=self.stats.get('last_kd_by_source',{})
   append(self.ctx.output_dir/'train_steps.jsonl',ev);emit(self.ctx.output_dir,status='TRAINING',**ev)
 def on_epoch_end(self,ctx,epoch):
  super().on_epoch_end(ctx,epoch)
  assert self.epoch_steps==STEPS[ctx.stage_index]
  assert self.exposures['native_3d']==COUNTS[PARENTS[ctx.stage_index]][1]
  if ctx.stage_index in CT_ONLY:assert self.zero['native_2d']==self.epoch_steps
  ev=dict(stage=ctx.stage,epoch=epoch+1,updates=self.epoch_steps,source_exposures=self.exposures,all_zero_mask_batches=self.zero,batch_size_histogram=self.tail,input_order_sha256={s:h.hexdigest() for s,h in self.order.items()},rng_sha256=state_sha256(capture_rng_state()),pid=os.getpid(),loader_seed=2027,next_epoch=epoch+1)
  if ctx.output_dir.is_relative_to(N/'outputs'):
   expected=next(x for x in read(N/'evidence/expected_epoch_orders.json')['rows'] if x['stage']==ctx.stage and x['epoch']==epoch+1)
   for field in ['updates','source_exposures','all_zero_mask_batches','batch_size_histogram','input_order_sha256']:assert ev[field]==expected[field],(ctx.stage,epoch,field)
   ev['preflight_order_and_exposure_match']=True
  write(ctx.output_dir/f'evidence/epoch_{ctx.stage}_{epoch+1}.json',ev);append(ctx.output_dir/'epoch_attempts.jsonl',ev);self.reset_epoch()
 def on_stage_end(self,ctx):
  before=model_state_sha256(ctx.model.state_dict());rng=capture_rng_state();start=time.monotonic();rows=[]
  anchor=self._active_entry.anchor.values if self.name=='mas' and self._active_entry else self.anchor if self.name=='si' else None
  if anchor:
   # Read-only diagnostics at the stage endpoint; no gradient or feature extraction.
   diffs={}
   for n,p in ctx.model.named_parameters():
    a=anchor[n];v=p.detach().cpu();slices=tuple(slice(0,k) for k in a.shape);diffs[n]=v[slices]-a.detach().cpu()
   rows+=layer_summaries(diffs,ctx.stage,'anchor_displacement',ctx.stage_index*2);del diffs
  super().on_stage_end(ctx);restore_rng_state(rng)
  assert model_state_sha256(ctx.model.state_dict())==before
  if self.name=='mas':
   assert self.stats['omega_samples'][ctx.stage]==dict(zip(SOURCES,COUNTS[PARENTS[ctx.stage_index]]))
   assert self.stats['omega_forwards'][ctx.stage]==self.stats['omega_samples'][ctx.stage]
   assert self.state.latest.anchor.model_state_sha256==before
   entry=self.state.accumulated_entry(ctx.stage);values=entry.importance.values
   assert all(torch.isfinite(v).all() and (v>=0).all() for v in values.values())
   rows+=layer_summaries(values,ctx.stage,'cumulative_Omega',ctx.stage_index*2)
  elif self.name=='si':
   assert all(torch.isfinite(v).all() and (v>=0).all() for v in self.omega.values())
   rows+=layer_summaries(self.omega,ctx.stage,'SI_importance',ctx.stage_index*2)
  if rows:csvwrite(ctx.output_dir/f'diagnostics/{ctx.stage}_state.csv',rows)
  write(ctx.output_dir/f'evidence/{ctx.stage}_consolidation.json',dict(method=self.name,stage=ctx.stage,terminal=ctx.stage=='T8',seconds=time.monotonic()-start,model_sha256=before,stats=getattr(self,'stats',{}),rng_preserved=True,source_weights={s:.5 for s in SOURCES}))

class AuditedMAS(AuditMixin,MAS):pass
class AuditedSI(AuditMixin,SI):pass
class AuditedLwF(AuditMixin,LwF):pass
class AuditedFT(AuditMixin,Vanilla):pass

def method_for(run,audited=True):
 h=dict(config(run)['method']);name=h.pop('name')
 if name=='mas':return (AuditedMAS if audited else MAS)(MASConfig(**h))
 if name=='si':return (AuditedSI if audited else SI)(config_for('si',**h))
 if name=='lwf':return (AuditedLwF if audited else LwF)(LwFConfig(**h))
 return (AuditedFT if audited else Vanilla)()

class Runner(ContinualRunner):
 def __init__(self,run,technical=None):
  p=plan(run);self.run_id=run;self.technical=technical
  cfg=p.config if not technical else dataclasses.replace(p.config,output_dir=str(N/'technical'),run_id=technical)
  super().__init__(p.spec,cfg,p.build_provider(),method_for(run),p.protocol_path,p.data)
 def _admit(self):
  if self._admitted:return
  if not self.technical:verify_freeze();assert read(N/'evidence/preparation.json')['status']=='PASS'
  super()._admit();ready,reasons=self.provider.is_formal_run_ready();assert ready,reasons
  assert read(N/"evidence/preparation.json")["status"]=="PASS"
  self._identity={'run_id':self.run_id,'technical':self.technical,'freeze_sha256':sha(N/'freeze.json') if (N/'freeze.json').exists() and not self.technical else None,'config_sha256':sha(N/f'configs/{self.run_id}.json'),'seed':2027,'protocol_sha256':self.spec.protocol_sha256,'initialization':'scratch'}
  p=self.layout.root/'provenance.json'
  if p.exists():assert read(p)==self._identity
  else:write(p,self._identity)
  write(self.layout.root/'evidence/runtime_policy.json',dict(utc=utc(),gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),torch=torch.__version__,cuda_build=torch.version.cuda,threads=torch.get_num_threads(),matmul_tf32=torch.backends.cuda.matmul.allow_tf32,cudnn_tf32=torch.backends.cudnn.allow_tf32,deterministic=torch.are_deterministic_algorithms_enabled(),amp=False,DDP=False,worker_file=__file__))
 def _check_checkpoint_identity(self,loaded):assert loaded.run_provenance==self._identity,'run provenance mismatch'
 def _load_stage_start_model(self,stage,**kw):
  m,path,h=super()._load_stage_start_model(stage,**kw)
  if stage=='T0':
   q=torch.load(N/'initialization/scratch_initial.pt',map_location='cpu',weights_only=False);m.load_state_dict(q['model']);assert model_state_sha256(m.state_dict())==read(N/'initialization/identity.json')['model_sha256']
   # CUDA state is independently initialized from seed 2027 by configure_runtime.
   restore_rng_state(q['rng'])
  return m,path,h
 def _build_loader(self,stage,epoch):
  loader=super()._build_loader(stage,epoch);assert len(loader)==STEPS[STAGES.index(stage)];return loader
 def _estimation_loaders(self,stage):
  loaders=super()._estimation_loaders(stage)
  def stream(source,loader):
   start=time.monotonic();total=COUNTS[PARENTS[STAGES.index(stage)]][SOURCES.index(source)]
   def progress(n):
    emit(self.layout.root,status='ESTIMATING_OMEGA',stage=stage,source=source,samples=n,total=total,seconds=time.monotonic()-start)
    if not self.technical and (self.layout.root/'yield_requested.json').exists():raise YieldToMainline('mainline priority; partial Omega discarded, complete training checkpoint retained')
   estimate.PROGRESS_CALLBACK=progress
   try:yield from loader
   finally:estimate.PROGRESS_CALLBACK=None
   append(self.layout.root/'omega_costs.jsonl',dict(stage=stage,source=source,samples=total,seconds=time.monotonic()-start))
  return {s:stream(s,loaders[s]) for s in SOURCES}
 def _save_recovery(self,ctx,epoch,path,*,complete):
  start=time.monotonic();super()._save_recovery(ctx,epoch,path,complete=complete)
  append(self.layout.root/'checkpoint_costs.jsonl',dict(stage=ctx.stage,epoch=epoch,step=ctx.scheduler.current_step,complete=complete,path=str(path),bytes=path.stat().st_size,seconds=time.monotonic()-start,loader_cursor={'epoch':epoch,'step_in_epoch':0},rng_sha256=state_sha256(capture_rng_state())))
  if not complete and not self.technical and (self.layout.root/'yield_requested.json').exists():raise YieldToMainline('mainline priority; full epoch checkpoint saved')
 def _record_progress(self,phase,stage,epoch,global_step,**details):
  if phase=="training" and epoch==0 and global_step==0 and not self.layout.resume(stage).exists():self._save_recovery(self.method.ctx,0,self.layout.resume(stage),complete=False)
  super()._record_progress(phase,stage,epoch,global_step,**details);append(self.layout.root/'lifecycle.jsonl',dict(phase=phase,stage=stage,epoch=epoch,step=global_step,**details));emit(self.layout.root,status=phase.upper(),stage=stage,epoch=epoch,step=global_step)
 def _evaluate_dev(self,model,stage):
  rng=capture_rng_state();start=time.monotonic()
  try:return super()._evaluate_dev(model,stage)
  finally:restore_rng_state(rng);append(self.layout.root/'evaluation_costs.jsonl',dict(stage=stage,split='dev',seconds=time.monotonic()-start))
 def run_stage(self,stage,**kw):
  start=time.monotonic();p=self.layout.complete(stage) if self.layout.complete(stage).exists() else self.layout.resume(stage)
  if p.exists():
   q=load_checkpoint(p,self.spec);assert q.epoch*STEPS[STAGES.index(stage)]==q.global_step
   append(self.layout.root/'recovery.jsonl',dict(stage=stage,path=str(p),sha256=sha(p),epoch=q.epoch,step=q.global_step,consolidation_complete=q.consolidation_complete,optimizer_nonempty=bool(q.optimizer_state_dict),rng_sha256=state_sha256(q.rng_state)));del q
  result=super().run_stage(stage,**kw);assert result.optimizer_steps==STEPS[STAGES.index(stage)]*10
  rec=dict(stage=stage,updates=result.optimizer_steps,updates_this_process=result.optimizer_steps_this_process,seconds_this_attempt=time.monotonic()-start,complete_sha256=sha(self.layout.complete(stage)),canonical_sha256=sha(self.layout.canonical(stage)),peak_gpu_allocated=torch.cuda.max_memory_allocated(),peak_gpu_reserved=torch.cuda.max_memory_reserved(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,model_sha256=result.canonical_model_state_sha256)
  write(self.layout.root/f'evidence/{stage}_complete.json',rec);return result

def import_t0(r):
 r._admit();r.layout.prepare();source=root(OWNER)
 if (r.layout.root/'evidence/T0_complete.json').exists():return
 assert read(source/'evidence/T0_complete.json')['updates']==9050
 q=load_checkpoint(source/'checkpoints/complete_T0.pt',r.spec);assert q.consolidation_complete and q.epoch==10 and q.global_step==9050
 if r.method.name=='mas':r.method.load_state_dict(q.method_state)
 elif r.method.name=='lwf':r.method.stats['steps_without_kd']=9050
 elif r.method.name!='vanilla':raise ValueError('SI cannot adopt T0')
 m=q.model.to(r.device);m.requires_grad_(True);o=build_optimizer(m,r.config.optimizer);s=build_scheduler(o,r._scheduler_config(905));q.restore_runtime(o,s)
 ctx=StageContext(r.spec,'T0',0,m,o,s,905,10,None,None,r.layout.root,r.device,lambda:r._estimation_loaders('T0'))
 r._save_recovery(ctx,10,r.layout.complete('T0'),complete=True)
 save_canonical_checkpoint(r.layout.canonical('T0'),model=m,spec=r.spec,current_stage='T0',model_init_seed=2027,head_init_seed=2027,method_name=r.method.name,protocol_path=r.protocol_path,run_provenance=r._identity)
 for folder,pattern in [('metrics','dev_T0*'),('predictions','dev_T0*'),('evidence','epoch_T0_*')]:
  (r.layout.root/folder).mkdir(exist_ok=True)
  for p in (source/folder).glob(pattern):shutil.copyfile(p,r.layout.root/folder/p.name)
 if r.method.name=='mas':
  (r.layout.root/'diagnostics').mkdir(exist_ok=True);shutil.copyfile(source/'diagnostics/T0_state.csv',r.layout.root/'diagnostics/T0_state.csv')
 write(r.layout.root/'evidence/T0_complete.json',dict(stage='T0',updates=9050,updates_this_process=0,shared_owner=OWNER,complete_sha256=sha(r.layout.complete('T0')),canonical_sha256=sha(r.layout.canonical('T0')),model_sha256=q.model_state_sha256))
 write(r.layout.root/'evidence/T0_lineage.json',dict(source=str(source),source_complete_sha256=sha(source/'checkpoints/complete_T0.pt'),model_sha256=q.model_state_sha256,optimizer_sha256=state_sha256(o.state_dict()),scheduler_sha256=state_sha256(s.state_dict()),rng_sha256=state_sha256(capture_rng_state()),MAS_importance_reused=r.method.name=='mas',new_T0_updates=0,new_T0_Omega_samples=0,LwF_empty_teacher_legal=r.method.name=='lwf'))
 del q,m,o,s,ctx;gc.collect();torch.cuda.empty_cache()

def train_stage(run,stage):
 require_gpu_authorization()
 p=plan(run);runtime(p);r=Runner(run);rr=r.layout.root;rr.mkdir(parents=True,exist_ok=True)
 lock=(rr/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 torch.cuda.reset_peak_memory_stats();r._admit()
 if stage=='T0' and run!=OWNER and r.method.name!='si':import_t0(r)
 elif not (rr/f'evidence/{stage}_complete.json').exists():r.run_stage(stage)
 if run in RUNS and all((rr/f'evidence/{st}_complete.json').exists() for st in STAGES):
  write(rr/'dev_complete.json',dict(status='DEV_COMPLETE',utc=utc(),run_id=run,stages=STAGES,logical_updates=63390,freeze_sha256=sha(N/'freeze.json')))
 emit(rr,status='STAGE_DEV_COMPLETE',stage=stage)

def test_stage(run,stage):
 require_gpu_authorization()
 seal=seal_check();verify_freeze();p=plan(run);runtime(p);rr=root(run)
 lock=(rr/'test.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (rr/f'evidence/test_{stage}.json').exists():return
 provider=p.build_provider();provider.midl_test_authorized=True;start=time.monotonic();path=rr/f'checkpoints/canonical_{stage}.pt'
 append(rr/'test_events.jsonl',dict(event='start',stage=stage,seal_sha256=sha(N/'outputs/dev_seal.json')))
 q=load_checkpoint(path,p.spec);m=q.model.cuda();m.requires_grad_(False)
 preds=collect_stage_predictions(m,p.spec,provider.eval_loaders(stage),stage)
 details=save_predictions(preds,p.spec,rr/f'predictions/test_{stage}.parquet','test');write(rr/f'metrics/test_{stage}_per_class.json',details);provider.assert_quarantine_within_budget()
 write(rr/f'evidence/test_{stage}.json',dict(status='COMPLETE',utc=utc(),stage=stage,seconds=time.monotonic()-start,checkpoint_sha256=sha(path),prediction_sha256=sha(rr/f'predictions/test_{stage}.parquet'),seal_sha256=sha(N/'outputs/dev_seal.json')))
 if all((rr/f'evidence/test_{st}.json').exists() for st in STAGES):write(rr/'test_complete.json',dict(status='TEST_COMPLETE',utc=utc(),stages=STAGES))

if __name__=='__main__':
 mode,run,stage=sys.argv[1:];start=time.monotonic()
 try:
  if mode=='train':train_stage(run,stage)
  elif mode=='test':test_stage(run,stage)
  else:raise ValueError(mode)
 except YieldToMainline as e:
  append(root(run)/'yields.jsonl',dict(stage=stage,reason=str(e)));emit(root(run),status='YIELDED_TO_MAINLINE',stage=stage);sys.exit(75)
 except BaseException as e:
  append(root(run)/'failures.jsonl',dict(mode=mode,stage=stage,error=repr(e),traceback=traceback.format_exc()));raise
 finally:append(root(run)/'process_costs.jsonl',dict(mode=mode,stage=stage,seconds=time.monotonic()-start,gpu_uuid=os.environ.get('CUDA_VISIBLE_DEVICES'),pid=os.getpid(),peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
