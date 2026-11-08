"""CR-Mean / CR-Moment / CR-Scale: shared classifier compensation candidates.

Sparse regularization uses a two-pass feature VJP; no historical image replay.
Old rows are analytically managed. Delayed-source BCE differentiates through
backbone features with the actual fixed old row, not through its implicit solve.
"""
import copy
import dataclasses
import time
from pathlib import Path
import torch
from remcil.compensation.math import affine_fit, compensate, stage_scales
from remcil.compensation.statistics import fixed_eval, probe_indices, extract_statistics, transport, metadata, preserve_rng
from remcil.compensation.visibility import first_open
from remcil.data.batch import collate_source_batch
from remcil.models.model import REMCILModel
from remcil.training.method import MethodAdapter
from remcil.training.rng import capture_rng_state, restore_rng_state
from remcil.training.provenance import append_event


@dataclasses.dataclass(frozen=True)
class CRConfig:
    variant: str
    lambda_reg: float = 1.0
    eta: float = 0.1
    probes_per_source: int = 64
    q: int = 20
    statistics_cap: int | None = None
    seed: int = 2027
    probe_microbatch_2d: int = 8
    probe_microbatch_3d: int = 4

    def __post_init__(self):
        if self.variant not in ('mean','moment','scale') or self.q<=0 or self.eta<=0 or self.lambda_reg<0:
            raise ValueError('invalid CR configuration')
        if self.probes_per_source<2 or self.statistics_cap not in (None,2048):
            raise ValueError('invalid probe/statistic budget')

    @classmethod
    def from_dict(cls,data):
        if set(data)!={'schema_version','method','method_hyperparameters'} or data['schema_version']!=1:
            raise ValueError('invalid CR method config schema')
        variant = data['method'].removeprefix('cr_')
        hyper=dict(data['method_hyperparameters'])
        if hyper.pop('variant',variant)!=variant:
            raise ValueError('CR variant mismatch')
        return cls(variant=variant,**hyper)

    def hyperparameters(self):
        return dataclasses.asdict(self)


def tensor_bytes(value):
    if isinstance(value,torch.Tensor):
        return value.numel()*value.element_size()
    if isinstance(value,dict):
        return sum(tensor_bytes(v) for v in value.values())
    if isinstance(value,(list,tuple)):
        return sum(tensor_bytes(v) for v in value)
    return 0


class CR(MethodAdapter):
    def __init__(self,config):
        self.config=config;self.name='cr_'+config.variant
        self.payload={'phase':'uninitialized','stage_index':-1,'cells':{},'step':0,'accounting':{}}
        self.teacher=None;self.ctx=None;self._deferred=None;self._saved_rows=None

    def describe(self):
        return {**super().describe(),'name':self.name,'uses_teacher':True,'uses_feature_statistics':True,
                'hyperparameters':self.config.hyperparameters(),
                'objective':'L_current + I_scheduled * lambda_reg * mean_old_classes(min_common_head_energy)',
                'old_head_policy':'analytic shared row; fixed teacher bias; no implicit supervised derivative',
                'memory':'one teacher plus full K and delta for legally opened disease/source cells',
                'amp':False,'recovery_granularity':'epoch boundary or completed-stage boundary'}

    def _event(self,kind,**data):
        append_event(self.ctx.output_dir/'diagnostics'/'cr_events.jsonl',{'event':kind,'stage':self.ctx.stage,
                     'step':self.payload['step'],**data})

    def _load_teacher(self,state):
        rng=capture_rng_state()
        try:
            teacher=REMCILModel(self.ctx.model.config,self.old)
            teacher.load_state_dict(state)
            teacher=teacher.to(self.ctx.device).eval()
            teacher.requires_grad_(False)
        finally:
            restore_rng_state(rng)
        return teacher

    @preserve_rng
    def on_stage_start(self,ctx):
        self.ctx=ctx;self.old=(ctx.spec.cumulative_head_size(ctx.stage_index-1) if ctx.stage_index else 0)
        self.datasets={g:loader.dataset for g,loader in ctx.train_source_loaders().items()}
        self.micro={g:(self.config.probe_microbatch_2d if ctx.spec.get_source(g).tensor_rank==4 else self.config.probe_microbatch_3d)
                    for g in ctx.spec.source_names}
        resuming=self.payload['phase']=='active' and self.payload['stage_index']==ctx.stage_index
        if not resuming:
            if self.payload['stage_index'] != ctx.stage_index-1:
                raise ValueError('CR history is not from immediately previous stage')
            cells=self.payload['cells']
            self.payload={'phase':'active','stage_index':ctx.stage_index,'cells':cells,'step':0,
                          'accounting':{},'probe_ids':{},'probe_indices':{},'teacher_features':{}}
            if self.old:
                from remcil.training.checkpoint import load_checkpoint
                previous=load_checkpoint(ctx.source_checkpoint_path,ctx.spec,expected_kind='canonical')
                self.payload['teacher_state']={k:v.detach().cpu().clone() for k,v in previous.model.state_dict().items()}
                self.payload['teacher_hash']=previous.model_state_sha256
                self.payload['w0']=previous.model.head.linear.weight.detach().cpu().clone()
                self.payload['b0']=previous.model.head.linear.bias.detach().cpu().clone()
                scales,zeta,diagnostics=stage_scales(self.payload['w0'],cells,self.config.eta)
                self.payload.update(scales=scales,zeta=zeta)
                self._event('stage_scales',**diagnostics)
                for g,ds in self.datasets.items():
                    ix=probe_indices(ds,g,ctx.stage,self.config.probes_per_source,self.config.seed)
                    if len(ix)<2:
                        raise ValueError(f'{g} has fewer than two current probes')
                    self.payload['probe_indices'][g]=ix
                    self.payload['probe_ids'][g]=[metadata(ds,i)[0] for i in ix]
        if self.payload['step'] != ctx.scheduler.current_step:
            raise ValueError('CR update count and scheduler disagree at resume')
        self.historical={c:tuple(g for (j,g),t in first_open(ctx.spec).items() if j==c and t<ctx.stage_index) for c in range(self.old)}
        self.probe_inputs={}
        if self.old:
            self.teacher=self._load_teacher(self.payload['teacher_state'])
            for g,ix in self.payload['probe_indices'].items():
                ds=self.datasets[g]
                if [metadata(ds,i)[0] for i in ix] != self.payload['probe_ids'][g]:
                    raise ValueError('resumed probe IDs no longer match current training pool')
                self.probe_inputs[g]=collate_source_batch([ds[i] for i in ix]).x
                self._read_count('probe_image',g,len(ix))
            if not resuming:
                self.payload['teacher_features']={g:h.cpu() for g,h in self._features(self.teacher).items()}
        self._event('stage_start',resumed=resuming,old_global_classes=self.old,probe_ids=self.payload.get('probe_ids',{}),
                    online_history_tensor_bytes=self.online_memory_bytes(),
                    resident_history_tensor_bytes=tensor_bytes(self.payload)+(tensor_bytes(self.teacher.state_dict()) if self.teacher else 0),
                    current_probe_input_bytes=tensor_bytes(self.probe_inputs))

    def _read_count(self,kind,source,n):
        key=f'{kind}:{source}'
        self.payload['accounting'][key]=self.payload['accounting'].get(key,0)+n

    def _features(self,model):
        out={}
        with fixed_eval(model),torch.no_grad():
            for g,images in self.probe_inputs.items():
                out[g]=torch.cat([model.forward_features(x.to(self.ctx.device)).detach()
                                 for x in images.split(self.micro[g])])
                self._read_count('teacher_probe_forward' if model is self.teacher else 'student_probe_forward',g,len(images))
        return out

    def _solve(self,features):
        transforms,fit={},{}
        for g,h in features.items():
            transforms[g],_,fit[g]=affine_fit(self.payload['teacher_features'][g].to(h.device),h)
        w,R,details=compensate(self.payload['w0'].to(self.ctx.device),self.payload['cells'],transforms,
                               self.historical,self.payload['scales'],self.payload['zeta'],self.config.variant)
        return w,R,transforms,fit,details

    def _write_head(self,w):
        with torch.no_grad():
            self.ctx.model.head.linear.weight[:self.old].copy_(w)
            self.ctx.model.head.linear.bias[:self.old].copy_(self.payload['b0'].to(self.ctx.device))

    def before_step(self,model):
        self._deferred=None;self._saved_rows=None
        if not self.old:
            return
        step=self.payload['step']+1
        if step%self.config.q==0 or step==self.ctx.steps_per_epoch*self.ctx.epochs:
            start=time.monotonic()
            features={g:h.detach().requires_grad_(True) for g,h in self._features(model).items()}
            w,R,_,fit,details=self._solve(features)
            value=float(R.detach())*self.config.lambda_reg
            if R.requires_grad:
                grads=torch.autograd.grad(self.config.lambda_reg*R,list(features.values()),allow_unused=True)
            else:
                grads=[None]*len(features)
            self._deferred=(dict(zip(features,grads)),value,fit,details,start)
            self._write_head(w)
        self._saved_rows=(model.head.linear.weight[:self.old].detach().clone(),model.head.linear.bias[:self.old].detach().clone())

    def after_backward(self,model):
        value=None
        if self._deferred is not None:
            grads,value,fit,details,start=self._deferred
            # Gradients in this release are all unscaled FP32 (AMP is disabled).
            supervised_sq=sum(float(p.grad.detach().double().square().sum()) for n,p in model.named_parameters()
                              if p.grad is not None and not n.startswith('head.'))
            # Compute exact compensation gradient norm without a full parameter clone:
            # autograd.grad per probe microbatch; add to existing supervised grads.
            compensation={}
            params=[(n,p) for n,p in model.named_parameters() if p.requires_grad and not n.startswith('head.')]
            with fixed_eval(model):
                for g,images in self.probe_inputs.items():
                    grad=grads[g]
                    if grad is None:
                        continue
                    for begin in range(0,len(images),self.micro[g]):
                        h=model.forward_features(images[begin:begin+self.micro[g]].to(self.ctx.device))
                        v=(h*grad[begin:begin+len(h)].to(h)).sum()
                        part=torch.autograd.grad(v,[p for _,p in params],allow_unused=True)
                        for (n,p),d in zip(params,part):
                            if d is not None:
                                if p.grad is None: p.grad=d.detach().clone()
                                else: p.grad.add_(d.detach())
                                if n not in compensation: compensation[n]=d.detach().clone()
                                else: compensation[n].add_(d.detach())
                    self._read_count('student_probe_vjp',g,len(images))
            comp_sq=sum(float(v.double().square().sum()) for v in compensation.values())
            self._event('compensation',objective=value,fit=fit,inner=details,
                        supervised_gradient_norm=supervised_sq**0.5,compensation_gradient_norm=comp_sq**0.5,
                        gradient_ratio=(comp_sq/(supervised_sq+1e-30))**0.5,
                        nonzero_fraction=(sum(int(v.count_nonzero()) for v in compensation.values())/
                                          max(1,sum(v.numel() for v in compensation.values()))),
                        wall_seconds=time.monotonic()-start)
        if self.old:
            # Existing optimizer excludes head decay; additionally prevent old-row
            # gradient, residual momentum and any future optimizer decay from moving it.
            for p in (model.head.linear.weight,model.head.linear.bias):
                if p.grad is not None: p.grad[:self.old].zero_()
                for v in self.ctx.optimizer.state.get(p,{}).values():
                    if isinstance(v,torch.Tensor) and v.shape==p.shape: v[:self.old].zero_()
        return value

    def post_step(self,model,current):
        if self._saved_rows is not None:
            with torch.no_grad():
                model.head.linear.weight[:self.old].copy_(self._saved_rows[0])
                model.head.linear.bias[:self.old].copy_(self._saved_rows[1])
        self.payload['step']+=1
        self._deferred=None;self._saved_rows=None

    def correct_head(self):
        if not self.old:
            return {}
        with torch.no_grad():
            w,R,A,fit,details=self._solve(self._features(self.ctx.model))
            self._write_head(w)
        self._event('checkpoint_head_correction',objective=float(R),fit=fit,inner=details)
        return A

    def on_epoch_end(self,ctx,epoch):
        self.correct_head()

    def on_stage_end(self,ctx):
        if self.payload['phase']=='complete':
            raise ValueError('CR consolidation was already completed')
        A=self.correct_head()
        old_cells,diag=transport(self.payload['cells'],A,ctx.stage_index-1,ctx.stage_index)
        sizes={g:loader.batch_size for g,loader in ctx.train_source_loaders().items()}
        fresh,selection=extract_statistics(ctx.model,self.datasets,ctx.spec,ctx.stage,coordinate=ctx.stage_index,
                                          batch_sizes=sizes,cap=self.config.statistics_cap,seed=self.config.seed)
        if set(old_cells)&set(fresh):
            raise ValueError('attempt to refresh a previously supervised cell')
        cells={**old_cells,**fresh}
        from remcil.training.runner import _write_json
        _write_json(ctx.output_dir/'diagnostics'/f'statistics_{ctx.stage}.json',selection)
        for g,n in selection['source_reads'].items(): self._read_count('statistics_image',g,n)
        self._event('consolidation',transport=diag,statistics_seconds=selection['wall_seconds'],
                    support={f'{c}:{g}':{k:v for k,v in cell.items() if not isinstance(v,torch.Tensor)} for (c,g),cell in fresh.items()})
        self.payload={'phase':'complete','stage_index':ctx.stage_index,'cells':cells,'step':self.payload['step'],
                      'accounting':self.payload['accounting'],'consolidation_steps':['final_head','transport_once','new_statistics','final_model_is_next_teacher']}
        self.teacher=None;self.probe_inputs={};self.datasets={};self.ctx=None

    def resource_summary(self,root,stage):
        import json
        path=Path(root)/'diagnostics'/'cr_events.jsonl'
        events=[json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []
        rows=[r for r in events if r['stage']==stage]
        starts=[r for r in rows if r['event']=='stage_start']
        steps=[r for r in rows if r['event']=='compensation']
        return {'history_tensor_bytes_peak':max((r['online_history_tensor_bytes'] for r in starts),default=0),
                'resident_history_tensor_bytes_peak':max((r.get('resident_history_tensor_bytes',0) for r in starts),default=0),
                'current_probe_input_bytes':max((r.get('current_probe_input_bytes',0) for r in starts),default=0),
                'compensation_wall_seconds_all_attempts':sum(r['wall_seconds'] for r in steps),
                'compensation_steps_logged_all_attempts':len(steps),
                'statistics_wall_seconds_all_attempts':sum(r['statistics_seconds'] for r in rows if r['event']=='consolidation'),
                'source_read_counters_restored_trajectory':self.payload.get('accounting',{}),
                'timing_note':'all-attempt logs retain retries; archived checkpoints excluded from online history bytes'}

    def online_memory_bytes(self):
        # Tensor history; checkpoint archive sizes and current probe cache reported separately.
        return tensor_bytes(self.payload.get('cells',{}))+tensor_bytes(self.payload.get('teacher_state',{}))

    def state_version(self):
        return 2*(self.payload['stage_index']+1)+(1 if self.payload['phase']=='complete' else 0)

    def checkpoint_state_dict(self):
        return {k:v for k,v in self.payload.items() if k not in ('step','accounting')}

    def checkpoint_runtime_state_dict(self):
        return {k:self.payload[k] for k in ('step','accounting')}

    def state_dict(self):
        return self.payload

    def load_state_dict(self,state):
        if state:
            self.payload=copy.deepcopy(state)
