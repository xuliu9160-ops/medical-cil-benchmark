"""Small adapters around audited runners; only the persistent queue launches this."""
import argparse,logging,dataclasses,types,time,traceback,os,sys
from common import *
from gate import guard

def verify_release():
 release=read(SUITE/'code_release.json')
 for path,digest in release['files'].items():assert sha(path)==digest,'frozen file changed: '+path

def diagnostics(method):
 import torch
 from remcil.training.provenance import append_event
 original_start=method.on_stage_start;original_extra=method.extra_loss
 def start(ctx):
  original_start(ctx);method._diag_ctx=ctx;method._diag_count=0
 def extra(model,current):
  value=original_extra(model,current);ctx=method._diag_ctx;i=method._diag_count;method._diag_count+=1
  if i in (0,1,9,99):
   params=[p for p in model.parameters() if p.requires_grad]
   def norm(loss):
    if loss is None or not loss.requires_grad:return 0.
    grads=torch.autograd.grad(loss,params,retain_graph=True,allow_unused=True)
    return sum(float(g.detach().double().square().sum()) for g in grads if g is not None)**.5
   append_event(ctx.output_dir/'diagnostics/loss_gradients.jsonl',{'stage':ctx.stage,'step':ctx.scheduler.current_step,'supervised_loss':float(current.total.detach()),'extra_loss':None if value is None else float(value.detach()),'supervised_gradient_l2':norm(current.total),'extra_gradient_l2':norm(value),'valid_decisions':current.total_valid_labels,'head_width':current.head_size,'old_outputs':0 if ctx.stage_index==0 else ctx.spec.cumulative_head_size(ctx.stage_index-1)})
  return value
 method.on_stage_start=start;method.extra_loss=extra
 return method

def initial_evidence(plan):
 import torch
 from remcil.models.factory import build_initial_model
 from remcil.training.checkpoint import model_state_sha256
 model=build_initial_model(plan.config.model_config,2,2027,2027)
 expected=read(SUITE/'initialization/initial_hashes.json')
 assert model_state_sha256(model.state_dict())==expected['cil_model_hash']
 return model

def cil(method):
 from remcil.training.runner import RunPlan,_write_json
 from remcil.training.provenance import environment
 from remcil.compensation.t0 import SharedT0,T0Config
 from remcil.cli.registry import entry_for
 plan=RunPlan.from_json(SUITE/'configs'/f'{method}_plan.json')
 adapter=SharedT0(T0Config.from_dict(read(SUITE/'configs/shared_t0_method.json'))) if method=='shared_t0' else entry_for(method).from_dict(method_config(method))
 adapter=diagnostics(adapter);runner=plan.build_runner(adapter)
 if method!='shared_t0':
  runner.run(allow_resume=True)
  hashes={m:read(runroot(m)/'t0_adoption.json')['actual_model_state_sha256'] for m in ['vanilla','lwf','mas'] if (runroot(m)/'t0_adoption.json').exists()}
  assert len(set(hashes.values()))==1
  _write_json(runroot(method)/'common_t0_verified.json',{'status':'PASS','hashes_available':hashes})
 else:
  # Common T0 is a physical boundary job, not a fourth CIL algorithm.
  runner._admit();runner.layout.prepare();_write_json(runner.layout.root/'provenance.json',runner._identity)
  _write_json(runner.layout.root/'environment.json',environment());_write_json(runner.layout.root/'resolved_config.json',read(SUITE/'configs/shared_t0_plan.json'))
  initial_evidence(plan)
  result=runner.run_stage('T0');assert result.optimizer_steps==9050
  _write_json(runner.layout.root/'status.json',{'status':'COMPLETED','stage':'T0','updates':9050,'model_state_sha256':result.canonical_model_state_sha256})

def preflight():
 import torch,copy,gc,tempfile
 from remcil.training.runner import RunPlan,StageContext
 from remcil.models.factory import build_initial_model
 from remcil.training.optimizer import build_optimizer
 from remcil.training.scheduler import build_scheduler
 from remcil.training.config import SchedulerConfig
 from remcil.training.engine import mixed_train_epoch
 from remcil.training.checkpoint import model_state_sha256,save_canonical_checkpoint
 from remcil.data.batch import collate_source_batch,MixedStageBatch
 from remcil.cli.registry import entry_for
 from remcil.training.rng import capture_rng_state,restore_rng_state
 from remcil.compensation.statistics import preserve_rng
 from torch.utils.data import Subset
 from remcil.data.synthetic import build_source_loader
 plan=RunPlan.from_json(SUITE/'configs/shared_t0_plan.json');provider=plan.build_provider();provider.assert_formal_ready()
 evidence=[]
 # Real native images, full architecture and effective batch, two updates per stage/method.
 # Temporary probe checkpoints cannot be loaded by a formal run.
 with tempfile.TemporaryDirectory(prefix='preflight_',dir=SUITE/'evidence') as td:
  for name in ['vanilla','lwf','mas']:
   method=entry_for(name).from_dict(method_config(name));model=initial_evidence(plan).to('cuda:0');previous=None;previous_hash=None
   for t,stage in enumerate(plan.spec.stage_names):
    model.head.expand(plan.spec.cumulative_head_size(stage));datasets=provider.train_datasets(stage)
    batches={g:collate_source_batch([datasets[g][i] for i in range(plan.config.batch_size[g])]) for g in SOURCES}
    mixed=MixedStageBatch.from_mapping(plan.spec,batches)
    optimizer=build_optimizer(model,plan.config.optimizer);scheduler=build_scheduler(optimizer,SchedulerConfig(2,0,.1))
    # Preflight importance uses exactly one legitimate sample/source; formal MAS uses full pools.
    factory=lambda:{g:build_source_loader(Subset(datasets[g],[0]),batch_size=1,shuffle=False) for g in SOURCES}
    ctx=StageContext(plan.spec,stage,t,model,optimizer,scheduler,2,1,previous,previous_hash,Path(td),torch.device('cuda:0'),factory)
    method.on_stage_start(ctx)
    result=mixed_train_epoch(model,[mixed,mixed],optimizer,plan.spec,scheduler=scheduler,stage=stage,extra_loss_fn=method.extra_loss,post_step_fn=method.post_step,step_adapter=method)
    h=model_state_sha256(model.state_dict());rng=capture_rng_state();method.on_stage_end(ctx);restore_rng_state(rng)
    assert model_state_sha256(model.state_dict())==h
    previous=str(Path(td)/f'{name}_{stage}.pt');save_canonical_checkpoint(previous,model=model,spec=plan.spec,current_stage=stage,model_init_seed=2027,head_init_seed=2027,method_name=method.name)
    previous_hash=h;evidence.append({'method':name,'stage':stage,'head_width':model.head.num_classes,'updates':result.num_optimizer_steps,'loss':result.current_loss_mean,'extra_loss':result.extra_loss_mean,'native_shapes':{g:list(b.x.shape) for g,b in mixed}})
   del method,model,optimizer,ctx,batches,mixed;gc.collect();torch.cuda.empty_cache()
 write(SUITE/'evidence/gpu_preflight.json',{'status':'COMPLETED','checks':evidence,'formal_weights_affected':False})

def main():
 p=argparse.ArgumentParser();p.add_argument('task',choices=['preflight','shared_t0','vanilla','lwf','mas','joint']);a=p.parse_args()
 guard();verify_release()
 if a.task=='preflight':preflight()
 elif a.task=='joint':
  from remcil.references.joint import JointRunner
  JointRunner(SUITE/'configs/joint.json').run(resume=(runroot('joint')/'checkpoints/resume.pt').exists())
 else:cil(a.task)
if __name__=='__main__':
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
 task=sys.argv[1];started=time.time();record={'task':task,'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),'started':started,'command':sys.argv,'status':'RUNNING','exit_code':None}
 path=SUITE/'queue/runtime'/f'shared5_s2027_r1_{task}.json';write(path,record)
 try:
  main();record.update(status='COMPLETED',exit_code=0)
 except BaseException:
  record.update(status='FAILED',exit_code=1,traceback=traceback.format_exc());raise
 finally:
  record.update(finished=time.time(),wall_seconds=time.time()-started);write(path,record)
  from status import snapshot
  snapshot()
