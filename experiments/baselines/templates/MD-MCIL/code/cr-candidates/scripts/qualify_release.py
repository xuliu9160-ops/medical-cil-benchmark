#!/usr/bin/env python3
"""Short full-architecture, real-input lifecycle and interrupted-resume gate."""
import argparse, dataclasses, gc, json, sys, time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from remcil.methods.vanilla import Vanilla
from remcil.training.runner import RunPlan
from remcil.training.checkpoint import load_checkpoint
from remcil.training.provenance import git_state, environment


class ObservedVanilla(Vanilla):
    def __init__(self, interrupt=False):
        super().__init__();self.interrupt=interrupt;self.handles=[];self.records=[];self.context=None
    def close(self):
        for handle in self.handles:handle.remove()
        self.handles=[];self.context=None;gc.collect()
        if torch.cuda.is_available():torch.cuda.empty_cache()
    def on_stage_start(self, ctx):
        for handle in self.handles:handle.remove()
        self.handles=[];self.context=ctx;self.step=ctx.scheduler.current_step;self.trace=[]
        self.old_size=0 if ctx.stage_index==0 else ctx.spec.cumulative_head_size(ctx.spec.stage_names[ctx.stage_index-1])
        self.old={n:p.detach().clone()[:self.old_size] for n,p in ctx.model.named_parameters() if n.startswith('head.')}
        for name in ['tokenizer_2d','tokenizer_3d','backbone','head']:
            def hook(module,args,output,name=name):
                self.trace.append({'module':name,'id':id(module),'input':list(args[0].shape),'output':list(output.shape)})
                self.trace=self.trace[-6:]
            self.handles.append(getattr(ctx.model,name).register_forward_hook(hook))
    def post_step(self, model, current):
        self.step+=1
        if self.step==1 or self.step==self.context.steps_per_epoch+1:
            assert len(self.trace)==6
            for name in ['backbone','head']:assert len({t['id'] for t in self.trace if t['module']==name})==1
            for name,rank in [('tokenizer_2d',4),('tokenizer_3d',5)]:
                trace=next(t for t in self.trace if t['module']==name);assert len(trace['input'])==rank
            for name,p in model.named_parameters():
                if name in self.old and self.old_size:
                    assert torch.equal(p[:self.old_size],self.old[name])
                    assert p.grad is not None and not p.grad[:self.old_size].count_nonzero()
            record={'stage':self.context.stage,'step':self.step,'head':model.head.num_classes,'loss':current.detached_total,'trace':list(self.trace),'old_rows_and_gradients_preserved':True}
            self.records.append(record);print(json.dumps(record),flush=True)
        if self.interrupt and self.context.stage=='T1' and self.step==self.context.steps_per_epoch+1:
            raise RuntimeError('qualification: intentional interruption after saved T1 epoch')


def main(plan_path, output):
    if output.exists():raise FileExistsError('qualification output record already exists')
    plan=RunPlan.from_json(plan_path)
    if plan.config.run_tier!='qualification':raise ValueError('qualification requires its own run tier')
    if not plan.config.device.startswith('cuda') or not torch.cuda.is_available():raise ValueError('final qualification requires the actual GPU')
    initial_git=git_state();assert not initial_git['dirty']
    started=time.monotonic();torch.set_num_threads(1);torch.set_num_interop_threads(1)
    first=ObservedVanilla();runner=plan.build_runner(first);a=runner.run(allow_resume=False);records=list(first.records);first.close();del runner
    resume_plan=dataclasses.replace(plan,config=dataclasses.replace(plan.config,run_id=plan.config.run_id+'_resume'))
    interrupted=ObservedVanilla(interrupt=True);runner=resume_plan.build_runner(interrupted)
    try:runner.run(allow_resume=False)
    except RuntimeError as error:
        if 'intentional interruption' not in str(error):raise
    else:raise AssertionError('interruption did not occur')
    interrupted.close();del runner
    resumed=ObservedVanilla();runner=resume_plan.build_runner(resumed);b=runner.run(allow_resume=True);records+=resumed.records;resumed.close();del runner
    comparisons=[]
    for x,y in zip(a.stages,b.stages,strict=True):
        exact=x.canonical_model_state_sha256==y.canonical_model_state_sha256
        if not exact:
            left=load_checkpoint(x.canonical_checkpoint_path,plan.spec).model.state_dict();right=load_checkpoint(y.canonical_checkpoint_path,plan.spec).model.state_dict()
            error=max(float((left[k]-right[k]).abs().max()) for k in left)
            assert all(torch.allclose(left[k],right[k],rtol=1e-5,atol=1e-6) for k in left)
            del left,right
        else:error=0.
        assert x.evaluation.to_dict()==y.evaluation.to_dict()
        comparisons.append({'stage':x.stage,'head':x.head_num_classes,'exact_model_state':exact,'maximum_parameter_abs_error':error,'metrics_identical':True,'resume_start_epoch':y.start_epoch})
    assert git_state()==initial_git
    result={'status':'PASS','run_tier':'qualification','eligible_for_main_table':False,'git':initial_git,'environment':environment(),'gpu':torch.cuda.get_device_name(0),'plan':str(plan_path),'checks':comparisons,'traces':records,'wall_seconds':time.monotonic()-started,'resume_tolerance':'same-GPU exact state preferred; otherwise float32 rtol=1e-5, atol=1e-6 and identical metrics required'}
    output.write_text(json.dumps(result,indent=2)+'\n');print('QUALIFICATION_PASS',result['wall_seconds'],flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',type=Path,required=True);p.add_argument('--output',type=Path,required=True);args=p.parse_args();main(args.plan,args.output)
