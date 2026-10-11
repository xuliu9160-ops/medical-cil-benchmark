#!/usr/bin/env python3
"""Short native-input qualification. No locked test access; no parameter search."""
import argparse,dataclasses,hashlib,json,os,time,traceback
from pathlib import Path
import torch
from torch.utils.data import Subset
from remcil.cli.registry import REGISTRY
from remcil.methods.additional_common import config_for
from remcil.training.runner import RunPlan,ContinualRunner
from remcil.data.synthetic import build_source_loader
from remcil.training.checkpoint import model_state_sha256
from remcil.models.factory import build_initial_model
from remcil.training.provenance import environment,git_state

def write(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix('.partial');temp.write_text(json.dumps(value,indent=2)+'\n');os.replace(temp,path)

class ShortProvider:
    def __init__(self,base):self.base=base
    def train_datasets(self,stage):
        # Three full logical updates, same batch sizes as formal experiments.
        return {s:Subset(ds,range(min(len(ds),96 if s=='native_2d' else 24))) for s,ds in self.base.train_datasets(stage).items()}
    def dev_loaders(self,stage):
        # Original CURRENT stage development set, never historical dev images.
        return {s:build_source_loader(Subset(loader.dataset,range(min(64,len(loader.dataset)))),8,shuffle=False)
                for s,loader in self.base.dev_loaders(stage).items()}
    def eval_loaders(self,stage):return self.dev_loaders(stage)
    def describe(self):return {'provider':'short_qualification_current_dev_only','base':self.base.describe(),
                              'test_images_read':False,'development_alias_for_evaluator_fixture':True}
    def preflight_quarantine(self):return self.base.preflight_quarantine()
    def assert_quarantine_within_budget(self):return self.base.assert_quarantine_within_budget()

def native_cost_probe(model,config):
    # Synthetic inputs with native dimensions, after qualification checkpoints;
    # this measures shared-model dimensional cost, not diagnostic performance.
    rows=[]
    for source,shape in [('native_2d',config.model_config.tokenizer_2d.image_size),
                         ('native_3d',config.model_config.tokenizer_3d.volume_size)]:
        x=torch.zeros((1,1,*shape),device='cuda:0')
        model.zero_grad(set_to_none=True);model(x).square().mean().backward();torch.cuda.synchronize()
        start=time.monotonic()
        for _ in range(3):
            model.zero_grad(set_to_none=True);model(x).square().mean().backward()
        torch.cuda.synchronize();seconds=(time.monotonic()-start)/3
        rows.append({'source':source,'input_shape':list(x.shape),'forward_backward_seconds_per_sample':seconds,
                     'synthetic_input':True,'optimizer_steps':0,'purpose':'shared native geometry cost only'})
    model.zero_grad(set_to_none=True)
    return rows

def main(a):
    torch.set_num_threads(1)
    plan=RunPlan.from_json(a.plan)
    output=Path(a.output);run_id=f'{a.method}_gpu_qualification'
    config=dataclasses.replace(plan.config,run_id=run_id,output_dir=str(output),epochs_per_stage=1,
                               run_tier='qualification',release_freeze=None,device='cuda:0')
    m=REGISTRY[a.method].adapter_class(config_for(a.method))
    start=time.monotonic();evidence={'method':a.method,'status':'RUNNING','code':git_state(),'environment':environment(),
        'protocol_sha256':plan.spec.protocol_sha256,'test_access':False,'hyperparameters':m.config.hyperparameters(),
        'purpose':'mechanism/resource qualification, not score calibration'}
    dest=output/f'{a.method}_gpu_preflight.json';write(dest,evidence)
    try:
        torch.cuda.reset_peak_memory_stats()
        initial=build_initial_model(config.model_config,plan.spec.cumulative_head_size('T0'),2027,2027)
        evidence['initial_model_sha256']=model_state_sha256(initial.state_dict());del initial
        run=ContinualRunner(plan.spec,config,ShortProvider(plan.build_provider()),m,protocol_path=plan.protocol_path)
        summaries=[]
        for stage in plan.spec.stage_names[:2]:
            t=time.monotonic();result=run.run_stage(stage);torch.cuda.synchronize()
            summaries.append({'stage':stage,'seconds':time.monotonic()-t,'optimizer_steps':result.optimizer_steps,
                              'state':m.describe()})
        if a.method=='si':assert m.stats['importance_sum']>0
        if a.method=='agem':assert m.stats['reference_steps']>0
        if a.method=='mir':assert m.stats['retrieval_steps']>0
        if a.method=='rclp':assert m.stats['feature_distillation']>0 and m.stats['propagated_cells']>0
        if a.method=='rebll':assert m.stats['akd']>0 and m.stats['propagated_cells']>0
        if a.method=='rldam':assert m.stats['wru_selections']>0
        evidence['native_cost_probe']=native_cost_probe(m.ctx.model,config)
        evidence.update(status='PASS',stages=summaries,peak_vram_bytes=torch.cuda.max_memory_allocated(),
                        gpu_name=torch.cuda.get_device_name(),wall_seconds=time.monotonic()-start)
        write(dest,evidence)
    except BaseException as error:
        evidence.update(status='FAILED',error=repr(error),traceback=traceback.format_exc(),wall_seconds=time.monotonic()-start)
        write(dest,evidence);raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--method',required=True);p.add_argument('--plan',required=True);p.add_argument('--output',required=True);main(p.parse_args())
