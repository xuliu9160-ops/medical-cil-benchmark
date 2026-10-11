"""One full T1-T3 sequence, genuine matching method T0 state, frozen last epoch."""
import argparse,time,shutil,logging
from pathlib import Path
import torch
from common import *
from remcil.training.runner import ContinualRunner,RunPlan,StageContext
from remcil.training.checkpoint import load_checkpoint,model_state_sha256
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.methods.regularizer_study import build

class StudyRunner(ContinualRunner):
 def run_stage(self,stage,*,allow_resume=True):
  if stage=='T0' and not self.layout.complete(stage).exists():
   self._admit();self.layout.prepare()
   src=load_checkpoint(self.adoption,self.spec,expected_kind='resume',expected_stage='T0')
   actual=model_state_sha256(src.model.state_dict());assert actual==read(STUDY/'evidence/t0_initial_check.json')[self.method.name]['model_sha256']
   assert src.consolidation_complete and src.method_name==self.method.name and src.global_step==9050
   self.method.load_state_dict(src.method_state)
   model=src.model.to(self.device);opt=build_optimizer(model,self.config.optimizer);sched=build_scheduler(opt,self._scheduler_config(905));src.restore_runtime(opt,sched)
   ctx=StageContext(self.spec,stage,0,model,opt,sched,905,10,None,None,self.layout.root,self.device,lambda:self._estimation_loaders(stage))
   self._save_recovery(ctx,10,self.layout.complete(stage),complete=True)
   write(self.layout.root/'t0_adoption.json',dict(source=str(self.adoption),model_sha256=actual,source_method_state_sha256=src.method_state_sha256 if hasattr(src,'method_state_sha256') else None,training_updates_here=0,source_state='complete actual method state; SI includes entire T0 path consolidation',no_cross_method_state=True))
   del src,model,opt,sched,ctx
  return super().run_stage(stage,allow_resume=allow_resume)

def main(name):
 logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s');verify();cfg=read(STUDY/'configs'/f'{name}_method.json');p=RunPlan.from_json(STUDY/'configs'/f'{name}_plan.json');freeze=read(p.config.release_freeze)
 assert sha(STUDY/'configs'/f'{name}_plan.json')==freeze['plan_sha256'] and sha(STUDY/'configs'/f'{name}_method.json')==freeze['method_sha256']
 m=build(cfg['method'],cfg['strength'],cfg['variant']);r=StudyRunner(p.spec,p.config,p.build_provider(),m,protocol_path=p.protocol_path,data_config=p.data);r.adoption=cfg['T0']
 event(kind='sequence_start',run_id=name,method=cfg['method'],strength=cfg['strength'],variant=cfg['variant'])
 result=r.run();assert [x.optimizer_steps for x in result.stages]==[9050,6040,6040,6040] and result.stages[0].optimizer_steps_this_process==0
 write(r.layout.root/'verification.json',dict(status='COMPLETED',T0_retrained=False,incremental_updates=18120,stages=['T1','T2','T3']))
 event(kind='sequence_complete',run_id=name)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--name',required=True);main(a.parse_args().name)
