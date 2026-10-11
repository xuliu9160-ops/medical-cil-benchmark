from c_runtime import *
import importlib.util,dataclasses,math,copy
from remcil.training.engine import mixed_train_step,compute_current_task_loss
from remcil.training.device import to_model
from remcil.training.stage_transition import prepare_model_for_stage
from remcil.training.rng import capture_rng_state
from remcil.training.runtime import configure_runtime
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.evaluation.artifacts import save_predictions

def main(family):
 start=time.monotonic();torch.set_num_threads(1);lease=gpu_lease();guard_writes();j=next(x for x in read(R/'configs/c_matrix.json') if x['method']==family);r=prepare(j);r.provider.assert_formal_ready()
 src=load_checkpoint(j['t0'],r.spec,expected_kind='resume',expected_stage='T0');assert src.consolidation_complete and src.global_step==9050;assert model_state_sha256(src.model.state_dict())==EXPECTED_MODEL;raw=torch.load(j['t0'],map_location='cpu',weights_only=False,mmap=True);assert raw['method_state_sha256']==EXPECTED_STATE[family];del raw
 if family=='si':assert src.method_state['stats']['path_steps']==9050
 write(R/'evidence'/f'{family}_T0_audit.json',{'model_sha256':EXPECTED_MODEL,'state_sha256':EXPECTED_STATE[family],'merged_state_sha256':state_sha256(src.method_state),'state_hash_definition':'remcil.training.checkpoint.state_sha256 nested canonical serialization; not file SHA','source':j['t0'],'checkpoint_file_sha256':sha(j['t0']),'updates':9050,'consolidation_complete':True,'effective_strengths':[x['strength'] for x in read(R/'configs/c_matrix.json') if x['method']==family]})
 del src;gc.collect()
 orig=P/'code/regularizer-mechanism-20260925/src/remcil/training/engine.py';assert sha(orig)==sha(R/'code/formal/src/remcil/training/engine.py');spec=importlib.util.spec_from_file_location('original_engine',orig);eng=importlib.util.module_from_spec(spec);sys.modules[spec.name]=eng;spec.loader.exec_module(eng)
 outputs=[];technical_updates=0;snapshot=R/'tmp'/f'{family}_technical_step5.pt'
 for mode in ['original','adapted','resume']:
  configure_runtime(r.config);src=load_checkpoint(j['t0'],r.spec,expected_kind='resume',expected_stage='T0');model=src.model;prepare_model_for_stage(model,r.spec,'T1');model.to(r.device);m=method(j);m.load_state_dict(src.method_state);assert effective(m)==j['strength'];opt=build_optimizer(model,r.config.optimizer);sched=build_scheduler(opt,r._scheduler_config(604));restore_rng_state(src.rng_state);del src
  ctx=StageContext(r.spec,'T1',1,model,opt,sched,604,10,j['canonical_t0'],EXPECTED_MODEL,R/'tmp'/family,r.device,lambda:r._estimation_loaders('T1'));m.on_stage_start(ctx);initial=model_state_sha256(model.state_dict());teacher_initial=model_state_sha256(m.teacher.model.state_dict()) if family=='lwf' else None
  if family=='lwf':assert not any(p.requires_grad for p in m.teacher.model.parameters())
  rows=[];grad_hash=[]
  def grad_probe(model,current):grad_hash.append(model_state_sha256({n:p.grad for n,p in model.named_parameters() if p.grad is not None}))
  loader=iter(r._build_loader('T1',0));begin=0
  if mode=='resume':
   d=torch.load(snapshot,map_location='cpu',weights_only=False);model.load_state_dict(d['model']);m.load_state_dict(d['method']);m.on_stage_start(ctx);opt.load_state_dict(d['optimizer']);sched.load_state_dict(d['scheduler']);
   for _ in range(5):next(loader)
   restore_rng_state(d['rng']);begin=5;del d
  for i in range(begin,10):
   b=next(loader);step=eng.mixed_train_step if mode=='original' else mixed_train_step
   result=step(model,b,opt,r.spec,stage='T1',extra_loss_fn=m.extra_loss,post_step_fn=m.post_step,before_optimizer_step_fn=grad_probe);sched.step();technical_updates+=1;assert math.isfinite(result.loss);rows.append(dataclasses.asdict(result))
   if mode=='adapted' and i==4:
    torch.save({'model':model.state_dict(),'method':m.state_dict(),'optimizer':opt.state_dict(),'scheduler':sched.state_dict(),'rng':capture_rng_state(),'step':5},snapshot)
  assert any(x['extra_loss'] is not None and x['extra_loss']>0 for x in rows)
  if family=='lwf':assert model_state_sha256(m.teacher.model.state_dict())==teacher_initial
  outputs.append({'mode':mode,'initial_model':initial,'final_model':model_state_sha256(model.state_dict()),'method_state':state_sha256(m.state_dict()),'rows':rows,'gradient_hashes':grad_hash,'scheduler':sched.state_dict()})
  # Scaling check uses the same real batch/model; its diagnostics are discarded.
  if mode=='original':
   model.train();cur=compute_current_task_loss(model,to_model(model,b),r.spec);low=m.extra_loss(model,cur);base=float(low.detach());old=effective(m)
   if family=='si':m.h['strength']=old*2
   else:m.config=dataclasses.replace(m.config,**{('lambda_old' if family=='lwf' else 'lambda_ewc'):old*2})
   high=m.extra_loss(model,cur);assert torch.allclose(high,2*low,rtol=1e-5,atol=1e-7);scaling={'base':base,'double':float(high.detach()),'ratio':float(high.detach())/base};del cur,low,high
  del model,m,opt,sched,ctx,loader,b;gc.collect();torch.cuda.empty_cache();print(family,mode,'done',flush=True)
 assert outputs[0]['initial_model']==outputs[1]['initial_model']==outputs[2]['initial_model']
 assert outputs[0]['final_model']==outputs[1]['final_model']==outputs[2]['final_model']
 assert outputs[0]['method_state']==outputs[1]['method_state']==outputs[2]['method_state']
 assert outputs[0]['rows']==outputs[1]['rows'] and outputs[1]['rows'][5:]==outputs[2]['rows']
 assert outputs[0]['gradient_hashes']==outputs[1]['gradient_hashes'] and outputs[1]['gradient_hashes'][5:]==outputs[2]['gradient_hashes']
 snapshot.unlink();write(R/'evidence'/f'{family}_technical.json',{'status':'PASS','technical_updates':technical_updates,'formal_updates':0,'tolerance':{'rtol':1e-5,'atol':1e-7},'max_abs':0,'relative_L2':0,'strict_same_device_hashes':True,'results':outputs,'scaling':scaling,'snapshot_boundary':'independent technical update5, not represented as an epoch','scheduler_total_steps':6040,'teacher_unchanged':family=='lwf'})
 # Recompute fixed T3 reference dev with the frozen provider and original aggregation.
 ck=Path(j['reference'])/'checkpoints/canonical_T3.pt';loaded=load_checkpoint(ck,r.spec,expected_stage='T3');model=loaded.model.to(r.device);pred=collect_stage_predictions(model,r.spec,r.provider.dev_loaders('T3'),'T3');report=evaluate_stage(r.spec,'T3',pred,history=[]);dest=R/'private'/f'{family}_reference_dev_T3.parquet';details=save_predictions(pred,r.spec,dest,'dev');old=read(Path(j['reference'])/'metrics/dev_T3_summary.json');new=report.to_dict();print('reference summary keys',new.keys(),flush=True)
 diffs=[]
 for a,b in zip(old['per_class'],new['per_class']):
  assert a['class_index']==b['class_index'];x=a['average_precision'];y=b['average_precision'];assert (x is None)==(y is None)
  if x is not None:assert math.isclose(x,y,rel_tol=1e-5,abs_tol=1e-7);diffs.append(abs(x-y))
 write(R/'evidence'/f'{family}_reference_dev_recheck.json',{'status':'PASS','reference':j['reference'],'GPU_UUID':UUID,'precision':'float32 AMP false','max_class_AP_difference':max(diffs),'summary':new,'per_source':details})
 write(R/'evidence'/f'{family}_acceptance.json',{'status':'PASS','family':family,'utc':utc(),'technical_updates':technical_updates,'formal_updates':0,'reference_dev_recomputed':True,'wall_seconds':time.monotonic()-start,'gpu_uuid':UUID,'test_accessed':False});print(family,'acceptance PASS',flush=True)
if __name__=='__main__':main(sys.argv[1])
