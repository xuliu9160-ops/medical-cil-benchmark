#!/usr/bin/env python3
"""Bounded real-GPU resource/correctness preflight; never a formal result."""
import copy,dataclasses,gc,json,time
from pathlib import Path
import torch
from remcil.training.runner import RunPlan,StageContext,_write_json
from remcil.training.checkpoint import load_checkpoint,save_canonical_checkpoint,state_sha256
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.engine import mixed_train_step
from remcil.methods.cr import CR,CRConfig
from remcil.compensation.statistics import extract_statistics,metadata
from remcil.compensation.math import solve_cell
from remcil.compensation.visibility import first_open
from remcil.data.synthetic import build_source_loader


class Selection:
    def __init__(self,dataset,indices):
        self.dataset=dataset;self.indices=indices
        self.rows=[dataset.rows[i] for i in indices]
        self.spec=dataset.spec;self.stage=dataset.stage;self.source=dataset.source
    def __len__(self):return len(self.indices)
    def __getitem__(self,i):return self.dataset[self.indices[i]]


def subset_with_support(dataset,spec,stage,source,limit=256):
    selected=set(range(min(limit,len(dataset))))
    # Only legal CURRENT-stage training labels; never dev/test.
    for c in spec.supervised_class_indices(stage,source):
        for label in (0,1):
            found=[]
            for i,row in enumerate(dataset.rows):
                value=row.observations.get(spec.global_classes[c])
                if value==label:found.append(i)
                if len(found)>=2:break
            selected.update(found)
    return Selection(dataset,sorted(selected))


def timed_step(model,batch,optimizer,spec,method=None):
    torch.cuda.synchronize();start=time.monotonic()
    result=mixed_train_step(model,batch,optimizer,spec,stage='T1',
            extra_loss_fn=method.extra_loss if method else None,
            post_step_fn=method.post_step if method else None,step_adapter=method)
    torch.cuda.synchronize()
    return time.monotonic()-start,result


def qualify(suite,gpu,root):
    root=Path(root);root.mkdir(parents=True,exist_ok=True)
    plan=RunPlan.from_json(suite['plans']['four'])
    config=dataclasses.replace(plan.config,run_tier='qualification',release_freeze=None,t0_import=None,
                               run_id=f'qual_gpu{gpu}',output_dir=str(root),device='cuda:0')
    from remcil.training.runtime import configure_runtime
    configure_runtime(config)
    spec=plan.spec;provider=plan.build_provider()
    descriptor=json.loads(Path(plan.config.t0_import).read_text())
    snapshot=load_checkpoint(descriptor['canonical'],spec,expected_kind='canonical')
    teacher=snapshot.model.to('cuda:0')
    ds0={g:subset_with_support(ds,spec,'T0',g) for g,ds in provider.train_datasets('T0').items()}
    torch.cuda.reset_peak_memory_stats()
    cells,stat_diag=extract_statistics(teacher,ds0,spec,'T0',coordinate=0,batch_sizes=config.batch_size)
    _write_json(root/'statistics_fixture.json',stat_diag)
    # CPU lifecycle tests cover exact recovery; real architecture adds actual I/O,
    # native 3D, 768-dimensional solves and the two-pass VJP on both GPUs.
    base=copy.deepcopy(teacher).expand_head(spec.cumulative_head_size('T1'))
    del teacher,snapshot;gc.collect();torch.cuda.empty_cache()
    ds1=provider.train_datasets('T1')
    batch_by_source={g:next(iter(build_source_loader(ds,batch_size=config.batch_size[g],shuffle=False))) for g,ds in ds1.items()}
    from remcil.data.batch import MixedStageBatch
    batch=MixedStageBatch.from_mapping(spec,batch_by_source)
    model=copy.deepcopy(base);opt=build_optimizer(model,config.optimizer)
    for _ in range(2):timed_step(model,batch,opt,spec)
    times=[timed_step(model,batch,opt,spec)[0] for _ in range(4)]
    vanilla=sum(times)/len(times);del model,opt;gc.collect();torch.cuda.empty_cache()
    results=[]
    for variant in ('mean','moment','scale'):
        torch.cuda.reset_peak_memory_stats()
        model=copy.deepcopy(base);opt=build_optimizer(model,config.optimizer)
        from remcil.training.config import SchedulerConfig
        scheduler=build_scheduler(opt,SchedulerConfig(total_steps=8,warmup_steps=0,min_lr_ratio=.1))
        ctx=StageContext(spec,'T1',1,model,opt,scheduler,8,1,descriptor['canonical'],None,root/variant,torch.device('cuda:0'),
                         lambda:{g:build_source_loader(ds,batch_size=config.batch_size[g],shuffle=False) for g,ds in ds1.items()})
        method=CR(CRConfig(variant,q=1))
        method.payload={'phase':'complete','stage_index':0,'cells':copy.deepcopy(cells),'step':9050,'accounting':{}}
        method.on_stage_start(ctx)
        # One natural warmup step, then perturb through current supervision.
        timed_step(model,batch,opt,spec,method);scheduler.step()
        measured=[]
        for _ in range(3):
            duration,result=timed_step(model,batch,opt,spec,method);scheduler.step();measured.append(duration)
        method.correct_head()
        diagnostics=[json.loads(line) for line in (root/variant/'diagnostics/cr_events.jsonl').read_text().splitlines()]
        grad=[r for r in diagnostics if r['event']=='compensation']
        if not any(r['compensation_gradient_norm']>0 and r['nonzero_fraction']>0 for r in grad[1:]):
            raise ValueError(f'{variant}: compensation gradient never reached model')
        # Save/reload exact method tensors including the real teacher and probe IDs.
        path=root/variant/'method_state.pt';torch.save(method.state_dict(),path)
        restored=CR(method.config);restored.load_state_dict(torch.load(path,map_location='cpu',weights_only=False))
        if state_sha256(restored.state_dict())!=state_sha256(method.state_dict()):raise ValueError('real CR state roundtrip mismatch')
        old=model.head.linear.weight[:method.old].detach().clone()
        if not torch.isfinite(old).all():raise ValueError('non-finite actual analytic head')
        # Worst-stage full-K solve cost is measured independently (14 old rows).
        start=time.monotonic()
        for c in range(14):
            w=method.payload['w0'][c%6].to('cuda:0').double()
            usable=[cell for (i,g),cell in cells.items() if i==c%6 and cell['valid']]
            Q=[cell['K'].to('cuda:0') for cell in usable]
            solve_cell(w,[torch.eye(model.head.embed_dim,device='cuda:0',dtype=torch.float64)]*len(Q),Q,[1/len(Q)]*len(Q),.1/(float(w.square().sum())+1e-8),variant)
        torch.cuda.synchronize();full_solve=time.monotonic()-start
        results.append({'variant':variant,'mean_step_every_q1':sum(measured)/len(measured),
                        'worst_stage_14_class_solve_seconds':full_solve,
                        'peak_vram_bytes':torch.cuda.max_memory_allocated(),'gradient_diagnostics':grad,
                        'real_method_state_roundtrip':'PASS'})
        del method,restored,model,opt,scheduler,ctx;gc.collect();torch.cuda.empty_cache()
    # P-Exposure's largest source microbatch (30 CT) must fit the SAME effective
    # sample/update budget; activation recomputation leaves the batch loss intact.
    exposure=RunPlan.from_json(suite['plans']['exposure']);erunner=exposure.build_runner()
    counts={g:len(ds) for g,ds in erunner.provider.train_datasets('T1').items()}
    e_batch=next(iter(erunner._build_loader('T1',0)))
    model=copy.deepcopy(base);model._current_microbatch_size=config.batch_size
    opt=build_optimizer(model,config.optimizer)
    torch.cuda.reset_peak_memory_stats()
    mixed_train_step(model,e_batch,opt,exposure.spec,stage='T1')
    exposure_peak=torch.cuda.max_memory_allocated()
    # Full scan overhead per stage is estimated conservatively from real legal
    # subset scans; full statistics remain the default, and no test score enters.
    rate=stat_diag['wall_seconds']/sum(stat_diag['source_reads'].values())
    stage_scan_seconds=rate*(30240+7239)
    estimates={}
    for q in (20,50,100):
        ratios=[]
        for r in results:
            overhead=max(0.,r['mean_step_every_q1']-vanilla)+r['worst_stage_14_class_solve_seconds']
            ratios.append(1+overhead/(q*vanilla)+stage_scan_seconds/(6040*vanilla))
        estimates[str(q)]=max(ratios)
    report={'status':'PASS','gpu':gpu,'vanilla_mean_step_seconds':vanilla,'variants':results,
            'estimated_max_cost_ratio':estimates,'statistics_full_scan_seconds_conservative':stage_scan_seconds,
            'statistics_cap':None,'exposure_30_CT_preflight':'PASS','exposure_peak_vram_bytes':exposure_peak,
            'notes':['qualification only; no heldout images used','q=1 instruments sparse overhead, formal q selected from 20/50/100',
                     'full K retained; 14-row worst-stage solve surcharge included','models/checkpoints here ineligible for formal tables']}
    _write_json(root/'qualification.json',report)
    return report
