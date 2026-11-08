from common import *
import gc,inspect,contextlib,logging,time
import torch
from remcil.training.runner import RunPlan,ContinualRunner,StageContext
from remcil.training.checkpoint import load_checkpoint,model_state_sha256,state_sha256
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.rng import restore_rng_state
from remcil.methods.regularizer_study import build
from remcil.methods.lwf import LwF,LwFConfig
from remcil.training.provenance import run_identity
EXPECTED_MODEL='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59'
EXPECTED_STATE={'ewc':'a75f1ae5f8662df000f47d45fe4ada5d35044f886e8dc9761ed6e1ce2df80f97','si':'1f3b448b6b87866d605c455fbe1cf61e7b404564adcea39a336f8e97052e1f7d','lwf':'51d7771748444aae3dbb89de9e8e190b9cccca279c829ecd86f2d2ce20b1adf0'}
def method(j):return LwF(LwFConfig(j['strength'],2)) if j['method']=='lwf' else build(j['method'],j['strength'],'original')
def effective(m):return m.h['strength'] if m.name=='si' else getattr(m.config,'lambda_old' if m.name=='lwf' else 'lambda_ewc')
class Runner(ContinualRunner):
 def __init__(self,j):
  self.job=j;p=RunPlan.from_json(j['plan']);super().__init__(p.spec,p.config,p.build_provider(),method(j),protocol_path=p.protocol_path,data_config=p.data)
 def _evaluate(self,model,stage):
  assert not self.job['test_enabled'];event(kind='test_entry_disabled',run=self.job['name'],stage=stage);return None
 def _restore_evaluation_history(self,stage):
  from remcil.evaluation.average_precision import PerClassAP
  from remcil.evaluation.aggregate import ClassAP
  restored=[]
  for old in self.spec.stage_names[:self.spec.stage_index(stage)]:
   path=self.layout.root/'metrics'/f'dev_{old}_summary.json';details_path=path.with_name(f'dev_{old}_per_class.json')
   assert path.exists() and details_path.exists()
   summary=read(path);details={(d['source'],d['class_id']):d for d in read(details_path)};classes=[]
   assert [c['class_index'] for c in summary['per_class']]==list(self.spec.seen_class_indices(old))
   for c in summary['per_class']:
    parts=[]
    for source,value in c['per_source'].items():
     d=details[source,c['class_index']];assert d['AP']==value;parts.append((source,PerClassAP(c['class_index'],value,d['positive']+d['negative'],d['positive'],d['negative'],True,None)))
    classes.append(ClassAP(c['class_index'],c['average_precision'],tuple(parts),tuple(n for n,_ in parts)))
   restored.append((old,tuple(classes)))
  self._dev_history=restored
 def run_stage(self,stage,*,allow_resume=True):
  if stage=='T0' and not self.layout.complete(stage).exists():
   self._admit();self.layout.prepare();src=load_checkpoint(self.job['t0'],self.spec,expected_kind='resume',expected_stage='T0')
   actual=model_state_sha256(src.model.state_dict());assert actual==(self.job['expected_model_hash'] if self.job.get('reproduction_mode')=='local' else EXPECTED_MODEL)
   assert src.consolidation_complete and src.method_name==self.method.name and src.global_step==9050
   raw=torch.load(self.job['t0'],map_location='cpu',weights_only=False,mmap=True);assert raw['method_state_sha256']==(self.job['expected_static_state_hash'] if self.job.get('reproduction_mode')=='local' else EXPECTED_STATE[self.method.name]);del raw
   if self.job.get('reproduction_mode')=='local':assert state_sha256(src.method_state)==self.job['expected_merged_state_hash']
   self.method.load_state_dict(src.method_state);assert effective(self.method)==self.job['strength']
   model=src.model.to(self.device);opt=build_optimizer(model,self.config.optimizer);sched=build_scheduler(opt,self._scheduler_config(905));src.restore_runtime(opt,sched)
   ctx=StageContext(self.spec,stage,0,model,opt,sched,905,10,None,None,self.layout.root,self.device,lambda:self._estimation_loaders(stage))
   self._save_recovery(ctx,10,self.layout.complete(stage),complete=True)
   write(self.layout.root/'t0_adoption.json',{'source':self.job['t0'],'model_sha256':actual,'method_state_sha256':state_sha256(src.method_state),'new_updates':0,'inherited_updates':9050,'effective_strength':effective(self.method)})
   del src,model,opt,sched,ctx;gc.collect();torch.cuda.empty_cache()
  start=time.monotonic();result=super().run_stage(stage,allow_resume=allow_resume);assert effective(self.method)==self.job['strength'];event(kind='stage_complete',run=self.job['name'],stage=stage,new_updates=result.optimizer_steps_this_process,wall_seconds=time.monotonic()-start);return result

def prepare(j):
 r=Runner(j);identity=run_identity(r.spec,r.config,r.method,r._data_config)
 write(r.config.release_freeze,{'git_commit':identity['git']['commit'],'protocol_sha256':identity['protocol_sha256'],'common_config_sha256':identity['common_config_sha256'],'method_hyperparameters':{r.method.name:identity['method_hyperparameters']},'data_config':r._data_config,'readiness':'GO','budget_approval':('user-invoked local fixed-strength continuation, 18120 updates, no T0 training' if j.get('reproduction_mode')=='local' else 'user fixed six strength scan, 18120 updates each, no T0 training'),'execution':{'cuda_visible_devices':UUID},'test_enabled':False,'adapter_sha256':sha(__file__)})
 return r
if __name__=='__main__':
 logging.basicConfig(level=logging.INFO);torch.set_num_threads(1);j=next(x for x in read(R/'configs/c_matrix.json') if x['name']==sys.argv[1]);lease=gpu_lease();guard_writes();assert read(R/'evidence'/f"{j['method']}_acceptance.json")['status']=='PASS';assert (R/'training_freeze.json').exists();r=Runner(j);result=r.run();assert [x.optimizer_steps for x in result.stages]==[9050,6040,6040,6040];assert result.stages[0].optimizer_steps_this_process==0;write(r.layout.root/'verification.json',{'status':'COMPLETED','new_formal_updates':18120,'inherited_T0_updates':9050,'test_evaluated':False,'gpu_uuid':UUID,'completed_utc':utc()})
