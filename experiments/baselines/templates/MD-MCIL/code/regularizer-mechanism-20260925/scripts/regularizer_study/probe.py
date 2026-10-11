"""100 discarded T1 updates, vanilla displacement, three fixed T0 importance maps.
Runs in its own process; no weights/optimizer/RNG/SI path flow into formal runs.
"""
import argparse,math,statistics,time
import torch
from common import *
from remcil.training.runner import RunPlan,ContinualRunner,StageContext
from remcil.training.checkpoint import load_checkpoint,load_for_stage,model_state_sha256
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.rng import restore_rng_state
from remcil.training.engine import compute_current_task_loss
from remcil.training.stage_transition import prepare_model_for_stage
from remcil.data.batch import assert_current_mixed_batch
from remcil.training.device import to_model
from remcil.methods.regularizer_study import build,reg_gradients,gradient_summary

def prepare_discarded_model(path,spec,device):
 model=load_for_stage(str(path),spec,'T1').model
 prepare_model_for_stage(model,spec,'T1')
 assert model.head.num_classes==spec.cumulative_head_size('T1')
 return model.to(device)

def main(method):
 verify();start=time.monotonic();p=RunPlan.from_json(TEMPLATE);provider=p.build_provider();provider.assert_formal_ready()
 r=ContinualRunner(p.spec,p.config,provider,build(method,1),protocol_path=p.protocol_path,data_config=p.data)
 source=load_checkpoint(RUNS['si']/'checkpoints/complete_T0.pt',p.spec,expected_kind='resume');restore_rng_state(source.rng_state);del source
 model=prepare_discarded_model(RUNS['si']/'checkpoints/canonical_T0.pt',p.spec,'cuda:0');model.train()
 opt=build_optimizer(model,p.config.optimizer);loader=r._build_loader('T1',0);sched=build_scheduler(opt,r._scheduler_config(len(loader)))
 ctx=StageContext(p.spec,'T1',1,model,opt,sched,len(loader),10,None,None,STUDY/'probe'/method,torch.device('cuda:0'))
 methods={}
 for name in [method,'mas']:
  m=build(name,.1 if name=='si' else 1,diagnostics=False)
  src=load_checkpoint(RUNS[name]/'checkpoints/complete_T0.pt',p.spec,expected_kind='resume');m.load_state_dict(src.method_state);del src
  m.on_stage_start(ctx);methods[name]=m
 initial=model_state_sha256(model.state_dict());rows=[]
 for step,batch in enumerate(loader,1):
  opt.zero_grad(set_to_none=True);batch=to_model(model,batch);assert_current_mixed_batch(p.spec,batch,'T1');current=compute_current_task_loss(model,batch,p.spec);current.total.backward()
  if step in [1,10,100]:
   task={n:p.grad for n,p in model.named_parameters()}
   for name,m in methods.items():rows.append(dict(method=name,step=step,modules=gradient_summary(reg_gradients(m,model),task)))
  opt.step();sched.step()
  if step==100:break
 assert step==100
 ratios=[next(r for r in rows if r['step']==step and r['method']=='mas')['modules']['all']['rho']/next(r for r in rows if r['step']==step and r['method']==method)['modules']['all']['rho'] for step in [10,100]]
 assert all(math.isfinite(x) and x>0 for x in ratios)
 ratio=statistics.median(ratios);base=.1 if method=='si' else 1.
 # Two points between original and a coarse MAS-sized target; only current T1 training.
 exponent=max(-3,min(6,round(math.log10(ratio))));multipliers=sorted(set([10.**exponent,10.**(exponent/2)]))
 strengths=[base*x for x in multipliers if not math.isclose(x,1)]
 write(STUDY/'evidence'/f'{method}_probe.json',dict(status='COMPLETED',method=method,steps=step,discarded=True,loss='current T1 masked BCE, no protection during discarded displacement probe',probe_rows=rows,ratio_MAS1_over_baseline=ratio,ratio_samples=ratios,candidates=strengths,rule='median rho ratio at pre-update steps10/100, nearest decade clipped exponent[-3,6]; geometric midpoint; omit duplicates/original',source_complete_states={n:str(RUNS[n]/'checkpoints/complete_T0.pt') for n in methods},initial_T1_model_sha256=initial,wall_seconds=time.monotonic()-start,peak_vram_bytes=torch.cuda.max_memory_allocated(),isolation='dedicated process exits; all official state loaded afresh; no rollback reuse'))
 event(kind='probe_complete',method=method,updates=100,candidates=strengths)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--method',choices=['ewc','si'],required=True);main(a.parse_args().method)
