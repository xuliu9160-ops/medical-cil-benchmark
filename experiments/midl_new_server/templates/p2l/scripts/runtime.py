"""Finite-stage runtime. Test is a separate sealed operation. All output stays in W."""
from common import *
import time,gc,copy,random,fcntl,traceback,resource
import numpy as np
import torch
from types import SimpleNamespace
from new_methods import PreparedMethod,build_encoder,model_config,encoder_subset,source_loss,parameter_groups
from remcil.models.factory import build_initial_model
from remcil.training.config import SchedulerConfig
from remcil.training.scheduler import WarmupCosineScheduler
from remcil.training.rng import capture_rng_state,restore_rng_state
from remcil.training.checkpoint import model_state_sha256,state_sha256
from remcil.training.device import to_model
from remcil.data.synthetic import build_mixed_stage_loader,build_source_loader,epoch_order_seed
from remcil.data.exposure import ExposureLoader
from remcil.methods.mas import MAS,MASConfig
from remcil.training.runner import StageContext
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions

def setup(seed):
 torch.set_num_threads(2);torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 torch.backends.mha.set_fastpath_enabled(False);torch.use_deterministic_algorithms(True)
def save_torch(path,obj):
 path=Path(path);assert path.resolve().is_relative_to(W);path.parent.mkdir(parents=True,exist_ok=True)
 tmp=path.with_suffix(path.suffix+f'.{os.getpid()}.partial');torch.save(obj,tmp);tmp.replace(path)
def cpu(obj):
 if torch.is_tensor(obj):return obj.detach().cpu()
 if isinstance(obj,dict):return {k:cpu(v) for k,v in obj.items()}
 if isinstance(obj,list):return [cpu(v) for v in obj]
 if isinstance(obj,tuple):return tuple(cpu(v) for v in obj)
 return obj
def enc_asset(c):
 d=read(MAINLINE/'dependencies.frozen.json')[c['_new']['encoder_dependency']]
 if d['status']=='AVAILABLE_VERIFIED':return d['asset']
 p=MAINLINE/'outputs/generated_assets'/f"{c['_new']['encoder_dependency']}.json";a=read(p)
 assert a['dependency_id']==c['_new']['encoder_dependency'];return a

def create_model(c,stage=0,initialize=True,tiny=False):
 seed=c['_new']['seed'];method=c['method'];counts=c['_new']['counts'];mc=model_config(tiny,seed)
 if method in ['preadapt','matched_T0','FT_matched','MAS_matched_lambda1']:
  if method=='preadapt' and initialize and not tiny:
   from dino_init import initialize as init
   m,table=init(mc,c['_initialization'],seed,seed,initial_classes=counts[0])
  else:m=build_initial_model(mc,counts[0],seed,seed)
  if initialize and method!='preadapt' and not tiny:
   a=enc_asset(c);assert sha(a['path'])==a['file_sha256'];cp=torch.load(a['path'],map_location='cpu',weights_only=False,mmap=True)
   s=encoder_subset(cp['model_state_dict']);assert model_state_sha256(s)==a['encoder_tensor_sha256']
   missing,unexpected=m.load_state_dict(s,strict=False);assert set(missing)=={'head.linear.weight','head.linear.bias'} and not unexpected
  for i in range(1,stage+1):m.expand_head(counts[i])
  m.requires_grad_(True)
 else:
  enc=build_encoder(mc,seed)
  if initialize and not tiny:
   a=enc_asset(c);assert sha(a['path'])==a['file_sha256'];cp=torch.load(a['path'],map_location='cpu',weights_only=False,mmap=True)
   s=encoder_subset(cp['model_state_dict']);assert model_state_sha256(s)==a['encoder_tensor_sha256'];enc.load_state_dict(s,strict=True)
  m=PreparedMethod(enc,'AdaptFormer64' if method=='AdaptFormer64_seqFT' else method,seed,counts)
  for i in range(stage+1):m.start_stage(i)
 return m

def expand(m,c,i):
 if isinstance(m,PreparedMethod):m.start_stage(i)
 else:m.expand_head(c['_new']['counts'][i]);m.requires_grad_(True)
def optimizer(m,total):
 if isinstance(m,PreparedMethod):groups,names=parameter_groups(m)
 else:
  h={id(p) for p in m.head.parameters()};groups=[{'params':[p for p in m.parameters() if p.requires_grad and id(p) not in h],'weight_decay':.05},{'params':[p for p in m.parameters() if p.requires_grad and id(p) in h],'weight_decay':0.}];names=[]
  for g in groups:
   ids={id(p) for p in g['params']};names.append({'weight_decay':g['weight_decay'],'names':[n for n,p in m.named_parameters() if id(p) in ids]})
 ids=[id(p) for g in groups for p in g['params']];assert len(ids)==len(set(ids)) and set(ids)=={id(p) for p in m.parameters() if p.requires_grad}
 opt=torch.optim.AdamW(groups,lr=1e-4,betas=(.9,.999),eps=1e-8);sched=WarmupCosineScheduler(opt,SchedulerConfig(total_steps=total,warmup_steps=int(total*.1),min_lr_ratio=.1))
 return opt,sched,names

def loader(c,provider,st,epoch):
 datasets=provider.train_datasets(st);spec=provider.spec;seed=epoch_order_seed(c['_new']['seed'],epoch)
 if c['_new']['protocol']=='exposure4':l=ExposureLoader(spec,datasets,st,{'native_2d':32,'native_3d':8},seed,False)
 else:l=build_mixed_stage_loader(spec,datasets,batch_size={'native_2d':32,'native_3d':8},shuffle=True,data_order_seed=seed,drop_last=False)
 assert len(l)*10==c['_new']['stage_updates'][spec.stage_index(st)]
 return l

def train_step(m,opt,sched,batch,c,mas=None):
 m.train();batch=to_model(m,batch);opt.zero_grad(set_to_none=True)
 a,b=[batch.get(s) for s in SOURCES];aux={}
 if isinstance(m,PreparedMethod):la,lb,aux=m.logical_forward(a.x,b.x)
 else:la,lb=m(a.x),m(b.x)
 n=la.shape[1];kind='asl' if c['method']=='P2L_CA' else 'bce';parts=[]
 for z,sb in [(la,a),(lb,b)]:
  mask=sb.valid_label_mask[:,:n];parts.append(source_loss(z,sb.target[:,:n],mask,torch.ones_like(mask),torch.ones_like(mask),kind))
 weights=[len(a.x)/(len(a.x)+len(b.x)),len(b.x)/(len(a.x)+len(b.x))] if c['_new']['protocol']=='exposure4' else [.5,.5]
 sup=sum(w*v for w,v in zip(weights,parts));loss=sup-aux.get('pull',0);pen=mas.extra_loss(m,None) if mas else None
 if pen is not None:loss=loss+pen
 if not torch.isfinite(loss):raise FloatingPointError('nonfinite objective')
 loss.backward()
 if any(not torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None):raise FloatingPointError('nonfinite gradient')
 opt.step();sched.step()
 return {'loss':float(loss.detach()),'supervised':float(sup.detach()),'pull':float(aux['pull'].detach()) if 'pull' in aux else None,'mas_penalty':float(pen.detach()) if pen is not None else None,'source_samples':{s:len(batch.get(s).x) for s in SOURCES},'source_weights':dict(zip(SOURCES,weights)),'vote_ids':aux['ids'].tolist() if 'ids' in aux else None,'actual_N':len(a.x)+len(b.x)}

def ctx_for(m,opt,sched,mas,c,provider,st,r):
 def pools():return {s:build_source_loader(ds,batch_size=32 if s=='native_2d' else 8,shuffle=False,drop_last=False) for s,ds in provider.train_datasets(st).items()}
 ctx=StageContext(spec=provider.spec,stage=st,stage_index=provider.spec.stage_index(st),model=m,optimizer=opt,scheduler=sched,steps_per_epoch=c['_new']['stage_updates'][provider.spec.stage_index(st)]//10,epochs=10,source_checkpoint_path=None,source_model_state_sha256=None,output_dir=r,device=next(m.parameters()).device,estimation_loader_factory=pools)
 if mas:mas.on_stage_start(ctx)
 return ctx

def checkpoint(m,opt,sched,c,stage,epoch,cursor,method_ref,complete=False):
 sd=cpu(m.state_dict())
 return {'schema':'midl_new_methods_v1','run_id':c['run']['run_id'],'config_sha256':sha(W/'configs'/f"{c['run']['run_id']}.json"),'stage_index':stage,'current_stage':f'T{stage}','epoch':epoch,'data_cursor':cursor,'data_epoch_seed':epoch_order_seed(c['_new']['seed'],epoch),'global_step':sched.current_step,'model_init_seed':c['_new']['seed'],'model_state_dict':sd,'model_tensor_sha256':state_sha256(sd),'optimizer':cpu(opt.state_dict()),'scheduler':sched.state_dict(),'rng':capture_rng_state(),'method_ref':method_ref,'complete':complete}

def eval_stage(m,c,provider,st,split,r):
 predpath=r/f'predictions/{split}_{st}.parquet';metric=r/f'metrics/{split}_{st}_per_class.json'
 if metric.exists():return
 start=time.monotonic();keep=capture_rng_state()
 if split=='dev':loaders=provider.dev_loaders(st)
 else:
  seal=read(W/f"outputs/seals/{c['_new']['protocol']}_s{c['_new']['seed']}.json")
  assert seal['freeze_sha256']==sha(W/'freeze.json')
  for rel,h in seal['dev_files'].items():assert sha(W/rel)==h
  provider.midl_test_authorized=True;provider.test_cohort='expert' if split=='test_expert' else 'silver';loaders=provider.eval_loaders(st)
 pred=collect_stage_predictions(m,provider.spec,loaders,st);details=save_predictions(pred,provider.spec,predpath,'dev' if split=='dev' else 'test');write(metric,details);provider.assert_quarantine_within_budget();restore_rng_state(keep)
 append(r/'costs.jsonl',{'component':'inference','split':split,'stage':st,'seconds':time.monotonic()-start,'batches':{s:len(l) for s,l in loaders.items()},'batch_size':8,'prediction_sha256':sha(predpath)})


def require_execution_admission(run):
 # Export adaptation: standalone explicit invocation, no source-server controller.
 assert run.endswith('_P2L_CA') and run in {x['run_id'] for x in read(W/'matrix.json')}
 assert os.environ.get('CUDA_VISIBLE_DEVICES'), 'Set one GPU explicitly when running training/evaluation.'


def train(run):
 c=conf(run);require_execution_admission(run);setup(c['_new']['seed']);verify_freeze();r=root(run);r.mkdir(parents=True,exist_ok=True)
 lock=(r/'worker.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (r/'dev_complete.json').exists():return
 assert c['method']=='P2L_CA';assert torch.cuda.is_available() and torch.cuda.device_count()==1
 p=plan(run);provider=p.build_provider();write(r/'quarantine_preflight.json',provider.preflight_quarantine());stages=list(p.spec.stage_names)
 if c['method'] in ['preadapt','matched_T0']:stages=stages[:1]
 mas=MAS(MASConfig(1.)) if c['method']=='MAS_matched_lambda1' else None
 cp=None;resume=r/'checkpoints/resume.pt';method_ref=None
 if resume.exists():cp=torch.load(resume,map_location='cpu',weights_only=False,mmap=True)
 complete_paths=sorted((r/'checkpoints').glob('complete_T*.pt'))
 if complete_paths:
  last=torch.load(complete_paths[-1],map_location='cpu',weights_only=False,mmap=True)
  if cp is None or (last['stage_index'],last['global_step'])>=(cp['stage_index'],cp['global_step']):cp=last
 if cp is None and c['_new']['t0_fork']:
  src=root(c['_new']['t0_fork']);f=src/'checkpoints/complete_T0.pt';assert (src/'dev_complete.json').exists()
  cp=torch.load(f,map_location='cpu',weights_only=False,mmap=True)
  assert sha(f)==read(src/'evidence/T0_complete.json')['checkpoint_sha256']
  assert cp['config_sha256']==sha(W/f"configs/{c['_new']['t0_fork']}.json")
  assert cp['complete'] and cp['epoch']==10 and cp['global_step']==c['_new']['stage_updates'][0] and cp['model_init_seed']==c['_new']['seed']
  assert read(src/'identity.json')['encoder_asset']==enc_asset(c)
  cp=dict(cp);cp['complete']=False;cp['run_id']=run;cp['config_sha256']=sha(W/f'configs/{run}.json');cp['method_ref']=None
  write(r/'fork.json',{'source':str(f),'file_sha256':sha(f),'model_tensor_sha256':cp['model_tensor_sha256'],'optimizer_state_sha256':state_sha256(cp['optimizer']),'rng_sha256':state_sha256(cp['rng']),'own_T0_new_updates':0,'source_own_T0_updates':c['_new']['stage_updates'][0],'common_preadaptation_is_not_own_T0':True,'MAS_fresh_omega_required':mas is not None})
 if cp:
  last=read(r/'last_completed_update.json') if (r/'last_completed_update.json').exists() else None
  if last:append(r/'recovery.jsonl',{'checkpoint_stage':cp['current_stage'],'checkpoint_step':cp['global_step'],'last_recorded_update':last,'discarded_recorded_updates':max(0,last['step']-cp['global_step']) if last['stage']==cp['current_stage'] else last['step'],'cursor':cp['data_cursor'],'epoch':cp['epoch']})
  assert cp['config_sha256']==sha(W/f'configs/{run}.json');m=create_model(c,cp['stage_index'],initialize=False);m.load_state_dict(cp['model_state_dict'],strict=True);assert state_sha256(m.state_dict())==cp['model_tensor_sha256'];method_ref=cp['method_ref']
  if mas and method_ref:
   assert sha(r/method_ref['path'])==method_ref['sha256'];mas.load_state_dict(torch.load(r/method_ref['path'],map_location='cpu',weights_only=False))
 else:m=create_model(c)
 m=m.cuda();torch.cuda.reset_peak_memory_stats();start=time.monotonic()
 write(r/'identity.json',{'pid':os.getpid(),'gpu_uuid':os.environ['CUDA_VISIBLE_DEVICES'],'config_sha256':sha(W/f'configs/{run}.json'),'freeze_sha256':sha(W/'freeze.json'),'started_utc':utc(),'encoder_asset':None if c['method']=='preadapt' else enc_asset(c)})
 for i,st in enumerate(stages):
  if cp is not None and i<cp['stage_index']:continue
  if cp is not None and i==cp['stage_index'] and cp['complete']:
   eval_stage(m,c,provider,st,'dev',r);continue
  if i>0 and (cp is None or i>cp['stage_index']):expand(m,c,i);m=m.cuda();cp=None
  opt,sched,groups=optimizer(m,c['_new']['stage_updates'][i]);write(r/f'evidence/{st}_parameter_groups.json',groups)
  epoch0=0;cursor0=0
  if cp is not None:
   opt.load_state_dict(cp['optimizer']);sched.load_state_dict(cp['scheduler']);restore_rng_state(cp['rng']);epoch0=cp['epoch'];cursor0=cp['data_cursor']
  ctx=ctx_for(m,opt,sched,mas,c,provider,st,r)
  for epoch in range(epoch0,10):
   epstart=time.monotonic();l=loader(c,provider,st,epoch);exposures={s:0 for s in SOURCES};order={s:hashlib.sha256() for s in SOURCES}
   for j,batch in enumerate(l):
    if epoch==epoch0 and j<cursor0:continue
    rec=train_step(m,opt,sched,batch,c,mas)
    for s in SOURCES:
     exposures[s]+=len(batch.get(s).x);order[s].update(json.dumps(list(batch.get(s).provenance.sample_id),separators=(',',':')).encode())
    step=sched.current_step
    write(r/'last_completed_update.json',{'stage':st,'epoch':epoch,'cursor':j+1,'step':step,'utc':utc()})
    if step<=2 or step%25==0:
     ev={'stage':st,'epoch':epoch,'cursor':j+1,'step':step,'utc':utc(),'seconds_this_epoch':time.monotonic()-epstart,'peak_allocated':torch.cuda.max_memory_allocated(),'peak_reserved':torch.cuda.max_memory_reserved(),**rec}
     write(r/'last_completed_update.json',ev);append(r/'train_steps.jsonl',ev);print(json.dumps(ev),flush=True)
   assert sched.current_step==(epoch+1)*len(l)
   save_torch(resume,checkpoint(m,opt,sched,c,i,epoch+1,0,method_ref))
   append(r/'costs.jsonl',{'component':'own_T0' if i==0 and c['method']!='preadapt' else ('preadaptation' if c['method']=='preadapt' else 'incremental'),'stage':st,'epoch':epoch+1,'updates':len(l),'seconds':time.monotonic()-epstart,'sample_exposures':exposures,'ordered_sample_hash':{s:h.hexdigest() for s,h in order.items()},'trainable_parameters':sum(p.numel() for p in m.parameters() if p.requires_grad),'total_parameters':sum(p.numel() for p in m.parameters()),'peak_allocated':torch.cuda.max_memory_allocated()})
  assert sched.current_step==c['_new']['stage_updates'][i]
  if mas:
   t=time.monotonic();before=state_sha256(m.state_dict());mas.on_stage_end(ctx);assert state_sha256(m.state_dict())==before
   counts={s:len(d) for s,d in provider.train_datasets(st).items()};assert mas.stats['omega_samples'][st]==counts and mas.stats['omega_forwards'][st]==counts
   rel=f'omega/{st}.pt';save_torch(r/rel,cpu(mas.state_dict()));method_ref={'path':rel,'sha256':sha(r/rel)}
   write(r/f'evidence/{st}_omega.json',{'complete':True,'samples':counts,'weights':{s:p.spec.source_sampling.weight(s) for s in SOURCES},'seconds':time.monotonic()-t,'terminal':st==stages[-1],'sha256':method_ref['sha256']});append(r/'costs.jsonl',{'component':'omega','stage':st,'seconds':time.monotonic()-t,'samples':sum(counts.values()),'updates':0})
  save_torch(r/f'checkpoints/complete_{st}.pt',checkpoint(m,opt,sched,c,i,10,0,method_ref,True))
  write(r/f'evidence/{st}_complete.json',{'stage':st,'updates':sched.current_step,'checkpoint_sha256':sha(r/f'checkpoints/complete_{st}.pt'),'model_tensor_sha256':state_sha256(m.state_dict()),'method_ref':method_ref})
  eval_stage(m,c,provider,st,'dev',r);cp=None;del opt,sched,ctx;gc.collect();torch.cuda.empty_cache()
 if c['method']=='preadapt':
  f=r/'checkpoints/complete_T0.pt';asset={'dependency_id':run,'path':str(f),'file_sha256':sha(f),'encoder_tensor_sha256':model_state_sha256(encoder_subset(m.state_dict())),'generated_utc':utc(),'updates':9050}
  dst=W/f'outputs/generated_assets/{run}.json'
  if dst.exists():assert read(dst)['file_sha256']==asset['file_sha256']
  else:write(dst,asset)
 write(r/'dev_complete.json',{'status':'DEV_COMPLETE','run_id':run,'stages':stages,'own_updates_represented':sum(c['_new']['stage_updates'][:len(stages)]),'new_updates':sum(c['_new']['stage_updates'][:len(stages)])-(c['_new']['stage_updates'][0] if c['_new']['t0_fork'] else 0),'seconds_this_process':time.monotonic()-start,'freeze_sha256':sha(W/'freeze.json'),'utc':utc()})

def test(run):
 c=conf(run);require_execution_admission(run);setup(c['_new']['seed']);verify_freeze();r=root(run);assert (r/'dev_complete.json').exists()
 if (r/'test_complete.json').exists():return
 p=plan(run);provider=p.build_provider()
 seal=W/f"outputs/seals/{c['_new']['protocol']}_s{c['_new']['seed']}.json";assert seal.exists();write(r/'test_opened.json',{'utc':utc(),'seal_sha256':sha(seal)})
 for i,st in enumerate(p.spec.stage_names):
  cp=torch.load(r/f'checkpoints/complete_{st}.pt',map_location='cpu',weights_only=False,mmap=True);m=create_model(c,i,False);m.load_state_dict(cp['model_state_dict'],strict=True);assert state_sha256(m.state_dict())==cp['model_tensor_sha256'];m=m.cuda()
  for split in ['test','test_expert']:eval_stage(m,c,provider,st,split,r)
  del cp,m;gc.collect();torch.cuda.empty_cache()
 write(r/'test_complete.json',{'status':'TEST_COMPLETE','utc':utc(),'run_id':run,'stages':list(p.spec.stage_names),'cohorts':['silver+CT','expert+CT'],'seal_sha256':sha(seal)})

if __name__=='__main__':
 mode,run=sys.argv[1:];start=time.monotonic()
 try:
  if mode=='train':train(run)
  elif mode=='test':test(run)
  else:raise ValueError(mode)
 except BaseException as e:append(root(run)/'failures.jsonl',{'mode':mode,'error':repr(e),'traceback':traceback.format_exc()});raise
 finally:append(root(run)/'process_costs.jsonl',{'mode':mode,'seconds':time.monotonic()-start,'gpu_uuid':os.environ.get('CUDA_VISIBLE_DEVICES'),'peak_rss_kib':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss})
