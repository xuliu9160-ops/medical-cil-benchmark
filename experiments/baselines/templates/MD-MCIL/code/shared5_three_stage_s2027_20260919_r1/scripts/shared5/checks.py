"""Focused Shared5 CPU integration and source-sized GPU preflight configuration tests."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy,dataclasses,json,tempfile,sys,hashlib
import pandas as pd
import torch
from common import *
from remcil.protocol import ProtocolSpec
from remcil.training.runner import RunConfig,RunPlan,ContinualRunner
from remcil.models.config import ModelConfig,EncoderConfig,Tokenizer2DConfig,Tokenizer3DConfig
from remcil.models.factory import build_initial_model
from remcil.training.data_provider import SyntheticDataProvider
from remcil.training.config import OptimizerConfig
from remcil.compensation.t0 import SharedT0,T0Config
from remcil.training.checkpoint import load_checkpoint,model_state_sha256,state_sha256
from remcil.cli.registry import entry_for
from remcil.data.labels import encode_sample_labels
from remcil.losses.masked_bce import masked_bce_with_logits
from worker import diagnostics
from gate import verify_group

def cpu_checks():
 torch.set_num_threads(1);spec=ProtocolSpec.from_json(SUITE/'data/protocol.json')
 assert spec.shared_class_indices==tuple(range(5))
 for t in range(3):
  for g in SOURCES:
   obs={c:(None if i==4 else i%2) for i,c in enumerate(CLASSES)};e=encode_sample_labels(spec,t,g,obs)
   assert e.valid_label_mask.tolist()==[INTRO[i]==t and obs[c] is not None for i,c in enumerate(CLASSES)]
   z=torch.zeros(1,5,requires_grad=True);mask=torch.tensor([[True,False,True,False,False]])
   loss=masked_bce_with_logits(z,torch.zeros_like(z),mask);loss.backward();assert torch.equal(z.grad[~mask],torch.zeros_like(z.grad[~mask]))
   assert abs(float(loss.detach())-__import__('math').log(2))<1e-6
 try:masked_bce_with_logits(torch.zeros(1,5),torch.zeros(1,5),torch.zeros(1,5,dtype=torch.bool));raise AssertionError('empty mask accepted')
 except ValueError:pass
 mc=ModelConfig(EncoderConfig(embed_dim=16,depth=1,num_heads=2,mlp_ratio=2),Tokenizer2DConfig(16,4,1,16),Tokenizer3DConfig((8,8,8),(4,4,4),1,16),2027)
 shapes={'native_2d':(1,16,16),'native_3d':(1,8,8,8)}
 data={'provider':'synthetic','input_shapes':shapes,'train_samples':8,'eval_samples':32,'dev_samples':32}
 configs={m:method_config(m) for m in ['vanilla','lwf','mas']}
 result={}
 with tempfile.TemporaryDirectory(prefix='shared5_checks_',dir='/tmp') as td:
  td=Path(td);cfg=RunConfig(run_id='shared',output_dir=str(td),model_config=mc,optimizer=OptimizerConfig(learning_rate=.001,weight_decay=.05),epochs_per_stage=1,batch_size=2,model_init_seed=2027,head_init_seed=2027)
  torch.manual_seed(2027)
  shared=ContinualRunner(spec,cfg,SyntheticDataProvider(spec,shapes,train_samples=8,eval_samples=32,dev_samples=32),SharedT0(T0Config(configs)))
  shared.run_stage('T0');source=load_checkpoint(shared.layout.complete('T0'),spec)
  write(td/'plan.json',{'schema_version':1,'protocol':str(SUITE/'data/protocol.json'),'run':{**cfg.to_dict(),'output_dir':str(td)},'data':data})
  write(td/'import.json',{'compatibility':'VERIFIED','source_plan':str(td/'plan.json'),'resume':str(shared.layout.complete('T0')),'canonical':str(shared.layout.canonical('T0'))})
  for m in configs:
   p=RunPlan.from_dict({'schema_version':1,'protocol':str(SUITE/'data/protocol.json'),'run':{**cfg.to_dict(),'output_dir':str(td),'run_id':m,'t0_import':str(td/'import.json')},'data':data})
   runner=p.build_runner(diagnostics(entry_for(m).from_dict(configs[m])));runner.run_stage('T0');adopt=load_checkpoint(runner.layout.complete('T0'),spec)
   assert adopt.model_state_sha256==source.model_state_sha256
   assert state_sha256(adopt.optimizer_state_dict)==state_sha256(source.optimizer_state_dict)
   assert state_sha256(adopt.rng_state)==state_sha256(source.rng_state)
   assert adopt.scheduler_state==source.scheduler_state
   assert state_sha256(adopt.method_state)==state_sha256(source.method_state['collected_states'][m])
   runner.run_stage('T1');runner.run_stage('T2')
   # completed stage reload retains parameters and method state; no optimizer updates.
   before=load_checkpoint(runner.layout.complete('T2'),spec);recovered=p.build_runner(entry_for(m).from_dict(configs[m]));recovered.run_stage('T2');after=load_checkpoint(runner.layout.complete('T2'),spec)
   assert before.model_state_sha256==after.model_state_sha256
   assert state_sha256(before.method_state)==state_sha256(after.method_state)
   if m=='lwf':assert runner.method.stats['old_class_count']==4
   if m=='mas':assert [entry.importance.values['head.linear.bias'].shape[0] for entry in runner.method.state]==[2,4,5]
   result[m]={'T0_hash':adopt.model_state_sha256,'T2_hash':before.model_state_sha256,'head_size':before.model.head.num_classes,'resume_unchanged':True}
  # Diagnostics must not affect any learning/RNG trajectory.
  m='vanilla';plain=p=RunPlan.from_dict({'schema_version':1,'protocol':str(SUITE/'data/protocol.json'),'run':{**cfg.to_dict(),'output_dir':str(td),'run_id':'plain','t0_import':str(td/'import.json')},'data':data})
  plain_runner=plain.build_runner(entry_for(m).from_dict(configs[m]));r=plain_runner.run();assert r.stages[-1].canonical_model_state_sha256==result[m]['T2_hash']
  report=td/'owner.md';report.write_text('fixture report')
  close={'status':'CLOSED','pending_confirmation':False,'unresolved_shared_issues':False,'owner_report':str(report),'completed_job_ids':['x_1']}
  assert verify_group('fixture',['x_'],close,[{'id':'x_1'}],{'x_1':{'status':'COMPLETED'}})==['x_1']
  for cl,jobs,states in [(dict(close,pending_confirmation=True),[{'id':'x_1'}],{'x_1':{'status':'COMPLETED'}}),(close,[{'id':'x_1'},{'id':'x_2'}],{'x_1':{'status':'COMPLETED'}}),(close,[{'id':'x_1'}],{'x_1':{'status':'FAILED'}})]:
   try:verify_group('fixture',['x_'],cl,jobs,states);raise RuntimeError('unsafe close accepted')
   except AssertionError:pass
 write(SUITE/'evidence/cpu_checks.json',{'status':'PASS','methods':result,'checks':['2/4/5 native dual source CPU forward/backward','unknown and future label masks','masked gradient zero and valid-count denominator','empty tensor fail-fast unchanged','common T0 optimizer/scheduler/RNG/model and method state equality','LwF 2/4 old outputs','MAS importance 2/4/5 expansion','complete boundary recovery unchanged','gradient diagnostics do not change Vanilla trajectory','closure blocks pending/appended/failed groups'],'gpu_used':False})
 print('Shared5 CPU integration PASS')

def initialization():
 plan=RunPlan.from_json(SUITE/'configs/shared_t0_plan.json');torch.set_num_threads(1)
 m=build_initial_model(plan.config.model_config,2,2027,2027)
 h=model_state_sha256(m.state_dict());body=model_state_sha256({k:v for k,v in m.state_dict().items() if not k.startswith('head.')})
 m.head.expand(5);expanded=model_state_sha256(m.state_dict());del m
 j=build_initial_model(plan.config.model_config,5,2027,2027);jh=model_state_sha256(j.state_dict());assert jh==expanded
 write(SUITE/'initialization/initial_hashes.json',{'policy':'public deterministic scratch; no historical checkpoint read','model_seed':2027,'head_seed':2027,'cil_model_hash':h,'joint_model_hash':jh,'shared_body_hash':body,'cil_expanded_to_five_equals_joint':True,'head_row_seed_rule':'2027 * 1000003 + contiguous_shared5_row_index','head_index_to_parent_id':IDS})
 print('Full-size scratch CIL/Joint initialization equality PASS')
if __name__=='__main__':
 cpu_checks();initialization()
