"""Source-only external analysis; original protocol, optimizer, MAS and evaluator."""
from __future__ import annotations
import argparse, copy, gzip, hashlib, json, math, os, time
from pathlib import Path
from types import SimpleNamespace
import torch
from remcil.models.factory import build_initial_model
from remcil.training.runner import RunPlan, _write_json
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.config import SchedulerConfig
from remcil.training.runtime import configure_runtime
from remcil.training.rng import capture_rng_state, restore_rng_state
from remcil.training.checkpoint import model_state_sha256
from remcil.training.run_lock import RunDirectoryLock
from remcil.training.device import to_model
from remcil.data.batch import collate_source_batch, prefix_slice_labels
from remcil.data.synthetic import build_source_loader, epoch_order_seed, source_order_seed
from remcil.losses.masked_bce import masked_bce_with_logits
from remcil.methods.mas import MAS, MASConfig
from remcil.evaluation.predictions import collect_source_predictions, StagePredictions
from remcil.evaluation.artifacts import save_predictions
from remcil.references.joint_data import JointSourceDataset


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(8<<20),b''): h.update(b)
    return h.hexdigest()


def atomic_save(path,obj):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.partial');torch.save(obj,tmp);os.replace(tmp,path)


def cpu_tree(obj):
    if torch.is_tensor(obj):return obj.detach().cpu().clone()
    if isinstance(obj,dict):return {k:cpu_tree(v) for k,v in obj.items()}
    if isinstance(obj,list):return [cpu_tree(v) for v in obj]
    if isinstance(obj,tuple):return tuple(cpu_tree(v) for v in obj)
    return obj


def tensor_bytes(obj):
    seen=set()
    def count(v):
        if torch.is_tensor(v):
            key=(v.untyped_storage().data_ptr(),v.untyped_storage().nbytes())
            if key in seen:return 0
            seen.add(key);return v.untyped_storage().nbytes()
        if isinstance(v,dict):return sum(count(x) for x in v.values())
        if isinstance(v,(list,tuple)):return sum(count(x) for x in v)
        return 0
    return count(obj)


class SourceModel(torch.nn.Module):
    """Keep global head slots; constant invalid logits have zero Jacobian."""
    def __init__(self,model,source,valid):
        super().__init__();self.source=source;self.config=model.config
        self.backbone=model.backbone;self.head=model.head
        name='tokenizer_2d' if source=='native_2d' else 'tokenizer_3d'
        self.add_module(name,getattr(model,name));self.valid=tuple(valid)
    def expand(self,n,valid):self.head.expand(n);self.valid=tuple(valid)
    def forward(self,x):
        rank=4 if self.source=='native_2d' else 5
        if x.ndim!=rank:raise ValueError('other-source input forbidden')
        tok=self.tokenizer_2d if rank==4 else self.tokenizer_3d
        z=self.head(self.backbone(tok(x)))
        mask=torch.zeros(z.shape[-1],device=z.device,dtype=torch.bool);mask[list(self.valid)]=True
        return z.masked_fill(~mask,0)


def make_model(plan,source,stage):
    cfg=plan.config
    base=build_initial_model(cfg.model_config,plan.spec.cumulative_head_size(stage),cfg.model_init_seed,cfg.head_init_seed)
    return SourceModel(base,source,plan.spec.evaluation_class_indices(stage,source))


def cil_indices(n,batch,steps,seed):
    """Use DataLoader itself, including iterator base-seed RNG consumption."""
    loader=torch.utils.data.DataLoader(range(n),batch_size=batch,shuffle=True,
        generator=torch.Generator().manual_seed(seed),num_workers=0,drop_last=False)
    iterator=iter(loader);result=[]
    for _ in range(steps):
        try:b=next(iterator)
        except StopIteration:iterator=iter(loader);b=next(iterator)
        result.append(b.tolist())
    return result


def source_dataset(provider,source,stage,joint=False):
    if joint:return JointSourceDataset(provider.spec,source,[provider._dataset(source,t,'train','supervision') for t in provider.spec.stage_names])
    return provider._dataset(source,stage,'train','supervision')


def dataset_records(ds):
    if isinstance(ds,JointSourceDataset):return ds.records
    from remcil.data.labels import encode_sample_labels
    rows=[]
    for r in ds.rows:
        e=encode_sample_labels(ds.spec,ds.stage,ds.source,r.observations)
        ds._check_mask_agreement(r,e.valid_label_mask)
        rows.append({'sample_id':r.sample_key,'patient_id':r.patient_id,'mask':e.valid_label_mask.tolist(),
            'target':e.target.masked_fill(~e.valid_label_mask,0).tolist(),'processed_checksum':r.processed_checksum})
    return rows


def record_digest(ds):return hashlib.sha256(json.dumps(dataset_records(ds),sort_keys=True).encode()).hexdigest()


def verify_freeze(suite):
    freeze=json.loads((suite/'code_release.json').read_text())
    import subprocess
    if subprocess.check_output(['git','-C',freeze['code_root'],'rev-parse','HEAD'],text=True).strip()!=freeze['git_commit']:raise ValueError('snapshot commit drift')
    if subprocess.check_output(['git','-C',freeze['code_root'],'status','--porcelain','--untracked-files=no'],text=True).strip():raise ValueError('snapshot tracked files dirty')
    for path,digest in freeze['files'].items():
        if sha(path)!=digest:raise ValueError('frozen file drift: '+path)
    return freeze


def gate(suite):
    """Read only: closures are authored by predecessor owners, never this batch."""
    req=json.loads((suite/'queue/dependencies.json').read_text())
    state=json.loads(Path(req['scheduler_state']).read_text())['jobs']
    for item in req['batches']:
        p=Path(item['closure_file'])
        if not p.exists():raise RuntimeError('WAITING_FOR_PREDECESSORS: missing '+str(p))
        closed=json.loads(p.read_text())
        if closed.get('status')!='CLOSED' or closed.get('pending_confirmation',True) or closed.get('unresolved_shared_issues',True):
            raise RuntimeError('predecessor not cleanly closed: '+str(p))
        if not closed.get('owner_report') or not Path(closed['owner_report']).is_file():raise RuntimeError('missing owner report')
        # Must cover all currently registered members, not only initial snapshot.
        jobs=[json.loads(p.read_text()) for p in Path(req['jobs_dir']).glob('*.json')]
        ids={j['id'] for j in jobs if any(j['id'].startswith(x) for x in item['job_prefixes'])}
        if not ids.issubset(set(closed.get('completed_job_ids',[]))):raise RuntimeError('closure omits appended jobs')
        if any(state.get(i,{}).get('status')!='COMPLETED' for i in ids):raise RuntimeError('failed/incomplete predecessor')
    return True


def evaluate(model,provider,spec,source,stage,root,split):
    ds=provider._dataset(source,stage,split,'evaluation')
    loader=build_source_loader(ds,batch_size=provider.eval_batch_size,shuffle=False)
    p=collect_source_predictions(model,loader,source)
    valid=set(spec.evaluation_class_indices(stage,source))
    assert all(not p.valid_label_mask[:,i].any() for i in range(p.head_size) if i not in valid)
    pred=StagePredictions(stage,((source,p),))
    metrics=save_predictions(pred,spec,root/'predictions'/f'{split}_{stage}.parquet',split)
    _write_json(root/'metrics'/f'{split}_{stage}_per_class.json',metrics)


def mas_context(model,plan,source,stage,method,ds,device):
    # Original MAS estimator and source weight .5, narrowed to one legal source.
    spec=SimpleNamespace(source_names=(source,),source_sampling=plan.spec.source_sampling)
    return SimpleNamespace(spec=spec,stage=stage,model=model,device=device,
        train_source_loaders=lambda:{source:build_source_loader(ds,batch_size=plan.config.batch_size[source],shuffle=False)})


def bind_initialization(cfg, root, actual):
    """Freeze a new deterministic local initialization once, then require it."""
    if cfg.get('reproduction_mode') != 'local':
        if actual != cfg['initial_state_sha256']:
            raise ValueError('initialization drift')
        return
    path = Path(root) / 'initialization.json'
    expected = {'model_state_sha256': actual, 'seed': cfg['seed'], 'source': cfg['source'],
                'method': cfg['method'], 'plan_sha256': sha(cfg['plan'])}
    if path.exists():
        if json.loads(path.read_text()) != expected:
            raise ValueError('local initialization drift')
    else:
        _write_json(path, expected)


def run(config_path,resume=False):
    cfg=json.loads(Path(config_path).read_text());suite=Path(cfg['suite'])
    from runtime import gpu_check, read, sha as file_sha
    job=read(cfg['isbi_job']);physical=gpu_check(job)
    frozen=read(suite/'S_FULL_FREEZE.json')
    for path,digest in frozen['files'].items():
        assert file_sha(path)==digest, path
    plan=RunPlan.from_json(cfg['plan']);root=Path(cfg['run_root']);spec=plan.spec;source=cfg['source'];joint=cfg['method']=='joint'
    stages=[spec.stage_names[-1]] if joint else list(spec.stage_names)
    if cfg.get('T0_only'):stages=stages[:1]
    configure_runtime(plan.config);provider=plan.build_provider();device=torch.device('cuda:0')
    with RunDirectoryLock(root):
        if (root/'status.json').exists() and not resume:raise ValueError('existing run; explicit resume required')
        if (root/'status.json').exists() and json.loads((root/'status.json').read_text()).get('status')=='COMPLETED':raise ValueError('completed run immutable')
        root.mkdir(parents=True,exist_ok=True);_write_json(root/'resolved_config.json',cfg)
        _write_json(root/'environment.json',{'torch':torch.__version__,'cuda':torch.version.cuda,'gpu':torch.cuda.get_device_name(),
            'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'precision':'fp32','amp':False,'physical_gpu':physical})
        model=make_model(plan,source,stages[0]);initial_hash=model_state_sha256(model.state_dict())
        bind_initialization(cfg, root, initial_hash)
        method=MAS(MASConfig(lambda_mas=1.0)) if cfg['method']=='mas' else None
        saved=torch.load(root/'resume.pt',map_location='cpu',weights_only=False) if resume and (root/'resume.pt').exists() else None
        if saved is None and cfg.get('T0_import'):
            checkpoint_source=Path(cfg['T0_import']);saved=torch.load(checkpoint_source,map_location='cpu',weights_only=False)
            assert saved['stage']=='T0' and saved['consolidated']
            expected=cfg.get('T0_hash') or read(checkpoint_source.parent.parent/'resources/T0.json')['model_sha256']
            assert model_state_sha256(saved['model'])==expected
            if method is None:saved['method']=None
            else:assert saved['method'] is not None
            saved['config_sha256']=sha(config_path)
            _write_json(root/'t0_adoption.json',{'source':str(checkpoint_source),'source_sha256':file_sha(checkpoint_source),'model_tensor_sha256':expected,'physical_gpu':physical,'source_totals':saved['totals'],'updates_here':0})
            saved['totals']={k:0. for k in saved['totals']}
            atomic_save(root/'resume.pt',saved)
        if saved and saved['config_sha256']!=sha(config_path):raise ValueError('resume config drift')
        totals=saved['totals'] if saved else {'train_seconds':0.,'importance_seconds':0.,'evaluation_seconds':0.,'save_seconds':0.,'updates':0,'exposures':0,'wall_seconds':0.}
        if saved:
            model.expand(spec.cumulative_head_size(saved['stage']),spec.evaluation_class_indices(saved['stage'],source))
            model.load_state_dict(saved['model']);method.load_state_dict(saved['method']) if method else None
        model.to(device);torch.cuda.reset_peak_memory_stats();attempt_start=time.monotonic();prior_wall=totals['wall_seconds']
        def log(event,**kw):
            row={'event':event,'time':time.time(),**kw}
            with (root/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        for stage in stages:
            if cfg.get('T0_hash') and stage!='T0' and not joint:
                proof=read(root/'resources/T0.json');actual=proof['model_sha256']
                if actual!=cfg['T0_hash']:
                    _write_json(Path(cfg['suite'])/'quarantine'/f'{cfg["id"]}.json',{'status':'BLOCKED_T0_MISMATCH','actual':actual,'expected':cfg['T0_hash'],'run_id':cfg['id']})
                    raise RuntimeError('S-full T0 mismatch; later stages blocked')
            if saved and stages.index(stage)<stages.index(saved['stage']):continue
            if stage!=stages[0] and (not saved or stage!=saved['stage']):
                model.expand(spec.cumulative_head_size(stage),spec.evaluation_class_indices(stage,source));model.to(device)
            ds=source_dataset(provider,source,stage,joint)
            with gzip.open(cfg['streams'][stage],'rt') as f:stream=json.load(f)
            if record_digest(ds)!=stream['records_sha256']:raise ValueError('source dataset binding drift')
            optimizer=build_optimizer(model,plan.config.optimizer)
            scheduler=build_scheduler(optimizer,SchedulerConfig(stream['total_steps'],int(stream['total_steps']*plan.config.warmup_ratio),plan.config.min_lr_ratio))
            cursor=0;consolidated=False
            if saved and stage==saved['stage']:
                optimizer.load_state_dict(saved['optimizer']);scheduler.load_state_dict(saved['scheduler']);restore_rng_state(saved['rng'])
                cursor=saved['cursor'];consolidated=saved['consolidated']
            ctx=mas_context(model,plan,source,stage,method,ds,device)
            if method and not consolidated:method.on_stage_start(ctx)
            def checkpoint(consolidated):
                t=time.monotonic();totals['wall_seconds']=prior_wall+time.monotonic()-attempt_start
                atomic_save(root/'resume.pt',{'model':cpu_tree(model.state_dict()),'method':cpu_tree(method.state_dict()) if method else None,
                    'optimizer':cpu_tree(optimizer.state_dict()),'scheduler':scheduler.state_dict(),'rng':capture_rng_state(),
                    'stage':stage,'cursor':cursor,'consolidated':consolidated,'totals':totals,'config_sha256':sha(config_path)})
                totals['save_seconds']+=time.monotonic()-t
            for start in range(cursor,stream['total_steps'],stream['save_interval']):
                end=min(start+stream['save_interval'],stream['total_steps']);torch.cuda.synchronize();begin=time.monotonic()
                loss_sum=reg_sum=0.;exposure=valid_labels=updates=0
                model.train()
                for pos in range(start,end):
                    indices=stream['batches'][pos];batch=to_model(model,collate_source_batch([ds[i] for i in indices]))
                    assert set(batch.provenance.source)=={source}
                    exposure+=len(indices)
                    z=model(batch.x);target,mask=prefix_slice_labels(batch.target,batch.valid_label_mask,z.shape[1])
                    allowed=set(model.valid);assert all(not mask[:,i].any() for i in range(mask.shape[1]) if i not in allowed)
                    if not mask.any():scheduler.step();cursor=pos+1;continue
                    optimizer.zero_grad(set_to_none=True)
                    loss=spec.source_sampling.weight(source)*masked_bce_with_logits(z,target,mask)
                    reg=method.extra_loss(model,None) if method else None
                    # Fixed diagnostic locations, no optimizer/RNG effects.
                    if pos in (10,100,stream['total_steps']-1) and reg is not None:
                        pars=list(model.parameters());g=torch.autograd.grad(loss,pars,retain_graph=True,allow_unused=True)
                        r=torch.autograd.grad(reg,pars,retain_graph=True,allow_unused=True)
                        log('gradient_scale',stage=stage,step=pos,supervision_norm=math.sqrt(sum(float(x.square().sum()) for x in g if x is not None)),regularizer_norm=math.sqrt(sum(float(x.square().sum()) for x in r if x is not None)))
                    (loss if reg is None else loss+reg).backward();optimizer.step();scheduler.step();cursor=pos+1;updates+=1
                    loss_sum+=float(loss.detach());reg_sum+=float(reg.detach()) if reg is not None else 0;valid_labels+=int(mask.sum())
                torch.cuda.synchronize();seconds=time.monotonic()-begin;totals['train_seconds']+=seconds;totals['updates']+=updates;totals['exposures']+=exposure
                assert exposure==sum(len(b) for b in stream['batches'][start:end])
                log('training_block',stage=stage,start=start,end=end,exposures=exposure,updates=updates,valid_labels=valid_labels,current_forwards=end-start,current_backwards=updates,current_loss=loss_sum/(end-start),regularization=reg_sum/(end-start),seconds=seconds)
                checkpoint(False);_write_json(root/'status.json',{'status':'RUNNING','stage':stage,'cursor':cursor})
            if not consolidated:
                torch.cuda.synchronize();begin=time.monotonic()
                if method:method.on_stage_end(ctx)
                torch.cuda.synchronize();totals['importance_seconds']+=time.monotonic()-begin
                log('consolidation',stage=stage,seconds=time.monotonic()-begin,details=method.describe() if method else None,valid_outputs=list(model.valid))
                checkpoint(True)
            deploy=root/'checkpoints'/f'deploy_{stage}.pt';atomic_save(deploy,cpu_tree(model.state_dict()))
            # Keep each stage's complete resume (not counted as necessary live state).
            import shutil
            shutil.copyfile(root/'resume.pt',root/'checkpoints'/f'complete_{stage}.pt')
            n=sum(p.numel() for p in model.parameters());invalid=(model.head.num_classes-len(model.valid))*(plan.config.model_config.encoder.embed_dim+1)
            _write_json(root/'resources'/f'{stage}.json',{'stage':stage,'parameters':n,'removable_invalid_head_parameters':invalid,
                'weight_payload_bytes':tensor_bytes(model.state_dict()),'weight_file_bytes':deploy.stat().st_size,
                'optimizer_payload_bytes':tensor_bytes(optimizer.state_dict()),'mas_payload_bytes':tensor_bytes(method.state_dict()) if method else 0,
                'resume_file_bytes':(root/'resume.pt').stat().st_size,'peak_vram_bytes':torch.cuda.max_memory_allocated(),
                'model_sha256':model_state_sha256(model.state_dict()),'checkpoint_sha256':sha(deploy),'totals':dict(totals),'kind':'measured'})
            begin=time.monotonic()
            for split in ('dev','test'):evaluate(model,provider,spec,source,stage,root,split)
            torch.cuda.synchronize();totals['evaluation_seconds']+=time.monotonic()-begin
            log('evaluation_complete',stage=stage,seconds=time.monotonic()-begin)
            saved=None
        totals['wall_seconds']=prior_wall+time.monotonic()-attempt_start
        _write_json(root/'status.json',{'status':'COMPLETED','source':source,'method':cfg['method'],'totals':totals,'initial_state_sha256':initial_hash,'peak_vram_bytes':torch.cuda.max_memory_allocated()})


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--resume',action='store_true');a=p.parse_args();run(a.config,a.resume)
