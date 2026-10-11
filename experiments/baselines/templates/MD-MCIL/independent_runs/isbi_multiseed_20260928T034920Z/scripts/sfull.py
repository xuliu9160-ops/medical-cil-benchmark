import sys,copy,json,gzip,math
from pathlib import Path
from runtime import R,B,read,write,sha
CODE=R/'code/unified-vs-separate-20260919'
sys.path.insert(0,str(CODE/'src'))
import sfull_engine as e
import torch
from remcil.training.runner import RunPlan
from remcil.references.joint_data import JointStream
UUID={0:'@GPU0_UUID@',1:'@GPU1_UUID@'}
def prepare():
 torch.set_num_threads(1);jobs=[];batch=R/'independent_runs/unified_vs_separate_20260919';models=read(B/'models.json')
 for seed in [2027,2028,2029]:
  pp=read(batch/'plans/four.json');pp['run'].update(model_init_seed=seed,head_init_seed=seed,base_data_order_seed=seed);pp['run']['model_config']['head_init_seed']=seed
  pp['run']['run_id']=f'isbi_sfull_base_s{seed}';pp['run']['output_dir']=str(B/'runs')
  planpath=B/'configs'/f'sfull_s{seed}_plan.json';write(planpath,pp);p=RunPlan.from_json(planpath);provider=p.build_provider();spec=p.spec;streams={}
  for source in spec.source_names:
   for stage in list(spec.stage_names)+(['joint'] if seed!=2027 else []):
    srcpath=batch/'plans'/f'four_{source}_{stage}.json.gz'
    with gzip.open(srcpath,'rt') as f:old=json.load(f)
    ds=e.source_dataset(provider,source,spec.stage_names[-1] if stage=='joint' else stage,stage=='joint');assert e.record_digest(ds)==old['records_sha256']
    new=copy.deepcopy(old)
    if seed!=2027:
     if stage=='joint':
      unions={s:e.source_dataset(provider,s,spec.stage_names[-1],True) for s in spec.source_names};js=JointStream(spec,unions,p.config.batch_size,seed)
      new['batches']=[js.indices(pos//js.steps_per_epoch)[source][pos%js.steps_per_epoch] for pos in range(old['total_steps'])]
     else:
      new['batches']=[];si=list(spec.source_names).index(source)
      for epoch in range(p.config.epochs_per_stage):new['batches']+=e.cil_indices(len(ds),p.config.batch_size[source],old['save_interval'],e.source_order_seed(e.epoch_order_seed(seed,epoch),si,2))
    assert len(new['batches'])==old['total_steps']
    out=B/'configs'/f'sfull_s{seed}_{source}_{stage}.json.gz'
    with gzip.open(out,'wt') as f:json.dump(new,f)
    streams[source,stage]=str(out)
  for source in spec.source_names:
   # T0 producer is the original source MAS trajectory with its genuine state.
   specs=[('mas',f'isbi_T0_sfull_{source}_s{seed}',True)] if seed!=2027 else []
   specs += [(r['method'],r['run_id'],False) for r in models if r['system']=='S-full' and r['seed']==seed and r['source']==source]
   for method,rid,t0 in specs:
    reference=batch/'runs'/f'uvs_four_{method}_{source}_20260919_r1';cfg=read(reference/'resolved_config.json');cfg.update(id=rid,suite=str(B),plan=str(planpath),seed=seed,run_root=str(B/'runs'/rid),T0_only=t0)
    cfg['streams']={t:streams[source,'joint' if method=='joint' else t] for t in ([spec.stage_names[-1]] if method=='joint' else spec.stage_names)}
    initial=e.make_model(p,source,spec.stage_names[-1] if method=='joint' else 'T0');cfg['initial_state_sha256']=e.model_state_sha256(initial.state_dict());cfg.pop('initial_state_path',None);del initial
    gpu=seed-2028 if seed!=2027 else (1 if source=='native_2d' else 0);deps=[]
    if not t0 and method!='joint':
     if seed==2027:
      src=batch/'runs'/f'uvs_four_mas_{source}_20260919_r1';cfg['T0_import']=str(src/'checkpoints/complete_T0.pt');cfg['T0_hash']=read(src/'resources/T0.json')['model_sha256']
     else:
      dep=f'isbi_T0_sfull_{source}_s{seed}';cfg['T0_import']=str(B/'runs'/dep/'checkpoints/complete_T0.pt');deps=[dep]
    job={'kind':'sfull_t0' if t0 else 'sfull','run_id':rid,'code':str(CODE),'gpu':gpu,'gpu_uuid':UUID[gpu],'seed':seed,'priority':1,'source':source,'method':method,'reference_run_id':reference.name,'reference_path':str(reference),'dependencies':deps,'expected_updates':[9050] if t0 else [27170] if method=='joint' else [9050,6040,6040,6040]}
    config=B/'configs'/f'{rid}_sfull.json';job['config']=str(config);jobpath=B/'configs'/f'{rid}_job.json';cfg['isbi_job']=str(jobpath);write(config,cfg);write(jobpath,job);jobs.append(job)
 write(B/'sfull_jobs.json',jobs)
 freeze=read(B/'S_FULL_FREEZE.json')
 for f in list((B/'configs').glob('*sfull*'))+[B/'scripts/sfull_engine.py',B/'scripts/sfull.py']:
  if f.is_file():freeze['files'][str(f)]=sha(f)
 write(B/'S_FULL_FREEZE.json',freeze)
 print('S-full jobs:',len(jobs))
def run(path):
 job=read(path);root=B/'runs'/job['run_id'];e.run(job['config'],resume=(root/'status.json').exists() or (root/'resume.pt').exists())
 status=read(root/'status.json');assert status['status']=='COMPLETED'
 write(root/'verification.json',{'status':'COMPLETED','job':job,'actual_status':status})
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(sys.argv[1])
