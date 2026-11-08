"""RB candidates: finite original-image replay with fixed ranking references.

No teacher, CR transport/head overwrite, historical BCE or importance penalty.
The existing runner uses unscaled FP32 throughout, no AMP and no gradient clip.
"""
import copy
import dataclasses
import hashlib
import json
import time
import torch
from remcil.ranking.math import reference,ranking_loss,violations,cell_diagnostics,structural_degeneracy
from remcil.ranking.memory import ObjectStore,select_current,quota,capture_file_metadata
from remcil.compensation.statistics import fixed_eval,preserve_rng
from remcil.compensation.visibility import first_open
from remcil.training.method import MethodAdapter
from remcil.training.provenance import append_event
from remcil.training.checkpoint import model_state_sha256


@dataclasses.dataclass(frozen=True)
class RBConfig:
    variant:str
    capacity:int=500
    lambda_reg:float=1.
    q:int=1
    selection_seed:int=20270031
    cell_sample_seed:int=20270032
    microbatch_2d:int=8
    microbatch_3d:int=4
    def __post_init__(self):
        if self.variant not in ('pair','instance','profile') or self.q not in (1,2,4):raise ValueError('invalid RB variant/q')
        if self.lambda_reg<0 or self.capacity<1 or min(self.microbatch_2d,self.microbatch_3d)<1:raise ValueError('invalid RB budget')
    @classmethod
    def from_dict(cls,data):
        if set(data)!={'schema_version','method','method_hyperparameters'} or data['schema_version']!=1:raise ValueError('invalid RB config')
        if not data['method'].startswith('rb_'):raise ValueError('RB method identity missing')
        hyper=dict(data['method_hyperparameters']);variant=data['method'][3:]
        if hyper.pop('variant',variant)!=variant:raise ValueError('RB identity mismatch')
        return cls(variant=variant,**hyper)
    def hyperparameters(self):return dataclasses.asdict(self)


class RB(MethodAdapter):
    def __init__(self,config):
        self.config=config;self.name='rb_'+config.variant;self.ctx=None
        self.payload={'phase':'uninitialized','stage_index':-1,'cells':{},'objects':{},'step':0,
                      'accounting':{},'events':0,'sampler_state':torch.Generator().manual_seed(config.cell_sample_seed).get_state()}
        self._deferred=None
    def describe(self):
        return {**super().describe(),'name':self.name,'uses_replay':True,'uses_stored_logits':True,
                'uses_current_data_only':False,'hyperparameters':self.config.hyperparameters(),
                'objective':'L_current + I_event * q * lambda * L_full_sampled_cell',
                'sampling':'uniform old disease then uniform previously opened source, missing coverage contributes zero',
                'head_policy':'ordinary optimizer; no analytic overwrite; no frozen old rows',
                'memory':'fixed legal first-supervision P/N; physical image dedup; no later label refill',
                'amp':False,'gradient_clipping':False,'recovery_granularity':'epoch or consolidated-stage boundary'}
    def _event(self,event,**data):
        append_event(self.ctx.output_dir/'diagnostics/rb_events.jsonl',{'event':event,'stage':self.ctx.stage,
                    'step':self.payload['step'],**data})
    def count(self,kind,g,n):
        k=f'{kind}:{g}';a=self.payload['accounting'];a[k]=a.get(k,0)+int(n)
    @preserve_rng
    def on_stage_start(self,ctx):
        self.ctx=ctx;quota(ctx.spec,self.config.capacity)
        self.store=ObjectStore(ctx.output_dir/'memory/objects')
        self.micro={g:self.config.microbatch_2d if ctx.spec.get_source(g).tensor_rank==4 else self.config.microbatch_3d for g in ctx.spec.source_names}
        self.old=ctx.spec.cumulative_head_size(ctx.stage_index-1) if ctx.stage_index else 0
        self.history={c:[g for (j,g),birth in first_open(ctx.spec).items() if j==c and birth<ctx.stage_index] for c in range(self.old)}
        resume=self.payload['phase']=='active' and self.payload['stage_index']==ctx.stage_index
        if not resume:
            if self.payload['stage_index']!=ctx.stage_index-1:raise ValueError('RB stage chain mismatch')
            self.payload.update(phase='active',stage_index=ctx.stage_index,step=0,events=0,accounting={})
        if self.payload['step']!=ctx.scheduler.current_step:raise ValueError('RB sampler/update counter differs from scheduler')
        for (c,g),cell in self.payload['cells'].items():
            if first_open(ctx.spec).get((c,g))!=cell['tau'] or cell['tau']>=ctx.stage_index:raise ValueError('RB illegal historical cell')
            for key in cell['positive_keys']+cell['negative_keys']:
                obj=self.payload['objects'][key]
                if not obj['valid_mask'][c] or obj['source']!=g or obj['source_stage']!=ctx.spec.stage_names[cell['tau']]:raise ValueError('illegal stored supervision')
        self.gen=torch.Generator();self.gen.set_state(self.payload['sampler_state'])
        self._event('stage_start',resumed=resume,old_classes=self.old,memory=self.memory_summary())
    def memory_summary(self):
        objs=list(self.payload['objects'].values())
        raw_sizes=[o['raw_metadata'].get('raw_file_bytes') for o in objs]
        known_raw=sum(v for v in raw_sizes if v is not None)
        return {'unique_images':len(objs),'capacity':self.config.capacity,
                'source_unique_images':{g:sum(o['source']==g for o in objs) for g in sorted({o['source'] for o in objs})},
                'tensor_bytes':sum(o['tensor_bytes'] for o in objs),'stored_file_bytes':sum(o['file_bytes'] for o in objs),
                'reference_tensor_bytes':sum(v.numel()*v.element_size() for cell in self.payload['cells'].values() for v in cell['reference'].values() if isinstance(v,torch.Tensor)),
                'raw_dependency_file_bytes':known_raw if all(v is not None for v in raw_sizes) else None,
                'raw_known_file_bytes':known_raw,
                'raw_unknown_size_images':sum(v is None for v in raw_sizes),
                'raw_missing_images':sum(o['raw_metadata'].get('raw_file_missing',False) for o in objs),
                'processed_capture_file_bytes':sum(o['raw_metadata'].get('processed_file_bytes') or 0 for o in objs),
                'processed_capture_images':sum(o['raw_metadata'].get('capture_input_kind')=='processed_cache' for o in objs),
                'file_accounting_note':'raw sizes are provenance only when using verified cache; replay reads finite memory objects; unknown raw sizes are not substituted'}
    def _scores(self,model,keys,c,g,kind):
        with fixed_eval(model),torch.no_grad():
            values=[]
            for begin in range(0,len(keys),self.micro[g]):
                part=keys[begin:begin+self.micro[g]]
                x=torch.stack([self.store.get(self.payload['objects'][key]) for key in part]).to(self.ctx.device)
                values.append(model(x)[:,c].detach())
                self.count(kind,g,len(part))
            return torch.cat(values) if values else torch.empty(0,device=self.ctx.device)
    def before_step(self,model):
        self._deferred=None
        if not self.old or (self.payload['step']+1)%self.config.q:return
        c=int(torch.randint(self.old,(),generator=self.gen));groups=self.history[c]
        g=groups[int(torch.randint(len(groups),(),generator=self.gen))] if groups else None
        self.payload['sampler_state']=self.gen.get_state();self.payload['events']+=1
        cell=self.payload['cells'].get((c,g))
        if cell is None or not cell['reference']['valid']:
            self._deferred={'c':c,'g':g,'skip':'missing_coverage' if cell is None else cell['reference']['reason'],'value':0.}
            return
        keys=cell['positive_keys']+cell['negative_keys'];start=time.monotonic()
        z=self._scores(model,keys,c,g,'replay_scan').requires_grad_(True)
        loss=self.config.q*self.config.lambda_reg*ranking_loss(z,cell['reference'],self.config.variant)
        grad=torch.autograd.grad(loss,z)[0].detach()
        self._deferred={'c':c,'g':g,'keys':keys,'grad':grad,'value':float(loss.detach()),
                        'scan_seconds':time.monotonic()-start,'start':start,'skip':None,
                        'active_endpoint_fraction':float((grad!=0).double().mean()),
                        'active_boundaries_by_layer':(violations(z.detach(),cell['reference'],self.config.variant)>0).double().mean(1).tolist()}
    def after_backward(self,model):
        d=self._deferred
        if d is None:return None
        if d['skip']:
            self._event('ranking',class_id=d['c'],source=d['g'],skip=d['skip'],objective=0.,q=self.config.q)
            return 0.
        params=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        supervised_sq=sum(float(p.grad.detach().double().square().sum()) for _,p in params if p.grad is not None)
        additions={};start=time.monotonic();used=0
        # Exactly the same model/input/eval mode as the scalar pass; no intervening step.
        with fixed_eval(model):
            active=torch.nonzero(d['grad']!=0).flatten().tolist()
            for begin in range(0,len(active),self.micro[d['g']]):
                ix=active[begin:begin+self.micro[d['g']]]
                x=torch.stack([self.store.get(self.payload['objects'][d['keys'][i]]) for i in ix]).to(self.ctx.device)
                logits=model(x)[:,d['c']]
                v=(logits*d['grad'][ix].to(logits)).sum()
                grads=torch.autograd.grad(v,[p for _,p in params],allow_unused=True)
                for (name,p),grad in zip(params,grads):
                    if grad is None:continue
                    if p.grad is None:p.grad=grad.detach().clone()
                    else:p.grad.add_(grad.detach())
                    if name not in additions:additions[name]=grad.detach().clone()
                    else:additions[name].add_(grad.detach())
                used+=len(ix)
        self.count('replay_vjp',d['g'],used)
        norm=sum(float(v.double().square().sum()) for v in additions.values())**.5
        by_group={}
        for prefix in ('tokenizer_2d.','tokenizer_3d.','backbone.','head.'):
            by_group[prefix]=sum(float(v.double().square().sum()) for name,v in additions.items() if name.startswith(prefix))**.5
        self._event('ranking',class_id=d['c'],source=d['g'],skip=None,objective=d['value'],q=self.config.q,
                    scan_seconds=d['scan_seconds'],vjp_seconds=time.monotonic()-start,wall_seconds=time.monotonic()-d['start'],
                    supervised_gradient_norm=supervised_sq**.5,ranking_gradient_norm=norm,
                    gradient_ratio=norm/(supervised_sq**.5+1e-30),gradient_norm_by_module=by_group,
                    nonzero_fraction=sum(int(v.count_nonzero()) for v in additions.values())/max(1,sum(v.numel() for v in additions.values())),
                    active_endpoint_fraction=d['active_endpoint_fraction'],active_boundaries_by_layer=d.get('active_boundaries_by_layer'),gradient_clipped=False,clip_policy='disabled in frozen common optimizer')
        return d['value']
    def post_step(self,model,current):
        self.payload['step']+=1;self._deferred=None
    @preserve_rng
    def on_stage_end(self,ctx):
        if self.payload['phase']!='active':raise ValueError('RB already consolidated')
        start=time.monotonic();datasets={g:loader.dataset for g,loader in ctx.train_source_loaders().items()}
        selections=select_current(datasets,ctx.spec,ctx.stage,self.config.capacity,self.config.selection_seed)
        modelhash=model_state_sha256(ctx.model.state_dict());tau=first_open(ctx.spec)
        # Read selected current images only; overlapping cells share one object.
        for g,ds in datasets.items():
            union=sorted({i for (c,s),sel in selections.items() if s==g for ix in sel['indices'].values() for i in ix})
            mapping={}
            for i in union:
                sample=ds[i]  # Required input and checksum validation still run first.
                raw=capture_file_metadata(ds,i)
                record=self.store.put(g,sample,raw,tensor_rank=ctx.spec.get_source(g).tensor_rank);mapping[i]=record['key']
                if record['key'] in self.payload['objects']:
                    raise ValueError('a physical sample appeared in multiple stages')
                self.payload['objects'][record['key']]=record;self.count('memory_capture',g,1)
            for (c,s),sel in selections.items():
                if s!=g:continue
                if (c,g) in self.payload['cells']:raise ValueError('cannot refresh old RB reference')
                pos=[mapping[i] for i in sel['indices']['1']];neg=[mapping[i] for i in sel['indices']['0']]
                z=self._scores(ctx.model,pos+neg,c,g,'reference_scan')
                ref=reference(z[:len(pos)],z[len(pos):])
                self.payload['cells'][c,g]={'positive_keys':pos,'negative_keys':neg,'tau':tau[c,g],
                    'reference_model_hash':modelhash,'reference_stage':ctx.stage,'reference':ref,
                    'selection':sel,'structurally_degenerate':structural_degeneracy(ref)}
        if len(self.payload['objects'])>self.config.capacity:raise ValueError('RB image capacity exceeded')
        diagnostics=[]
        for (c,g),cell in self.payload['cells'].items():
            keys=cell['positive_keys']+cell['negative_keys']
            z=self._scores(ctx.model,keys,c,g,'diagnostic_scan')
            diagnostics.append({'class_id':c,'source':g,'tau':cell['tau'],'reference_stage':cell['reference_stage'],
                                'structurally_degenerate':cell['structurally_degenerate'],**cell_diagnostics(z,cell['reference'])})
        from remcil.training.runner import _write_json
        _write_json(ctx.output_dir/'diagnostics'/f'ranking_{ctx.stage}.json',{'stage':ctx.stage,'cells':diagnostics,
            'memory':self.memory_summary(),'method':self.name,'full_fixed_cells':True,'q':self.config.q,
            'accounting':self.payload['accounting'],'wall_seconds':time.monotonic()-start})
        # Commit all fresh references once. Resume from epoch checkpoint reruns the
        # deterministic capture; complete checkpoint skips it via the shared runner.
        self.payload.update(phase='complete')
        self._event('consolidation',memory=self.memory_summary(),wall_seconds=time.monotonic()-start)
        self.store.cache.clear()
    def resource_summary(self,root,stage):
        return {'ranking_memory':self.memory_summary(),'source_read_counters_restored_trajectory':self.payload['accounting'],
                'ranking_events':self.payload['events'],'diagnostics':'diagnostics/rb_events.jsonl','gradient_clip_policy':'none','AMP':False}
    def state_version(self):return 2*(self.payload['stage_index']+1)+(self.payload['phase']=='complete')
    def checkpoint_state_dict(self):return {k:v for k,v in self.payload.items() if k not in ('step','events','accounting','sampler_state')}
    def checkpoint_runtime_state_dict(self):return {k:self.payload[k] for k in ('step','events','accounting','sampler_state')}
    def state_dict(self):return self.payload
    def load_state_dict(self,state):
        if state:self.payload=copy.deepcopy(state)
