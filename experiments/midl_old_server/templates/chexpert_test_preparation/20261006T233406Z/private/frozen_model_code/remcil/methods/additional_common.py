"""Shared support, not a baseline combination. Stored truth is immutable.
Pseudo labels, masks and teacher stage have a separate per-cell payload.
"""
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass, replace
import math
import random
import torch
import torch.nn.functional as F
from remcil.data.labels import encode_sample_labels
from remcil.memory.record import MemoryRecord, records_from_batch
from remcil.memory.reservoir import ReservoirMemory
from remcil.training.method import MethodAdapter
from remcil.training.snapshot import load_frozen_snapshot

DEFAULTS = {
 'si': {'strength': .1, 'damping': .1},
 'agem': {'capacity': 500, 'replay_batch_size': 4, 'seed': 2027},
 'mir': {'capacity': 500, 'replay_batch_size': 4, 'seed': 2027, 'candidates': 50},
 'rclp': {'capacity': 500, 'replay_batch_size': 4, 'seed': 2027, 'feature_strength': 1., 'feature_layer_fraction': .75},
 'rebll': {'capacity': 500, 'replay_batch_size': 4, 'seed': 2027, 'alpha': 1.2, 'beta': .7, 'lambda_akd': .15, 'lambda_er': .30, 'pseudo_threshold': .5},
 'rldam': {'capacity': 500, 'replay_batch_size': 4, 'seed': 2027, 'margin_strength': 1., 'margin_power': .25, 'wru_candidates': 200},
}
@dataclass(frozen=True)
class AdditionalConfig:
    method: str
    values: dict
    @classmethod
    def from_dict(cls, data):
        if set(data) != {'schema_version', 'method', 'method_hyperparameters'}:
            raise ValueError('requires exact config schema keys')
        name = data['method']
        if data['schema_version'] != 1 or name not in DEFAULTS:
            raise ValueError('unknown method/schema')
        given = data['method_hyperparameters']
        if set(given) - set(DEFAULTS[name]):
            raise ValueError('unknown hyperparameter')
        values = {**DEFAULTS[name], **given}
        for k,v in values.items():
            if isinstance(v,bool) or not isinstance(v,(int,float)) or not math.isfinite(v) or v<0:
                raise ValueError(f'invalid {k}: {v}')
        for k in ('capacity','replay_batch_size','seed','candidates','wru_candidates'):
            if k in values and (not isinstance(values[k],int) or (k!='seed' and values[k]<1)):
                raise ValueError(f'{k} must be a positive integer')
        if values.get('capacity',0)>500: raise ValueError('capacity exceeds ER')
        if name=='si' and values['damping']<=0: raise ValueError('damping must be positive')
        if name=='rebll' and not (0<=values['lambda_akd']<=1 and 0<=values['pseudo_threshold']<=1):
            raise ValueError('invalid coefficient/threshold')
        return cls(name,values)
    def hyperparameters(self): return dict(self.values)

def config_for(name,**kw):
    return AdditionalConfig.from_dict(dict(schema_version=1,method=name,method_hyperparameters=kw))

@contextmanager
def preserved_eval(model):
    modes=[(m,m.training) for m in model.modules()]
    buffers={k:v.detach().clone() for k,v in model.named_buffers()}
    cuda=list(range(torch.cuda.device_count())) if torch.cuda.is_initialized() else []
    with torch.random.fork_rng(devices=cuda):
        model.eval()
        try: yield
        finally:
            for m,mode in modes: m.training=mode
            with torch.no_grad():
                for k,v in model.named_buffers(): v.copy_(buffers[k])

def allowed_cells(spec,source,width,device=None):
    mask=torch.zeros(spec.num_classes,dtype=torch.bool,device=device)
    for stage in spec.stage_names: mask[list(spec.supervised_class_indices(stage,source))]=True
    mask[width:]=False
    return mask

def record_from_item(item):
    return MemoryRecord(**{k:item[k] for k in ('sample_id','patient_id','study_id','source','source_stage','split')},
        x=item['x'].detach().cpu().clone(),target=item['target'].detach().cpu().clone(),
        valid_label_mask=item['valid_label_mask'].detach().cpu().clone())

def dataset_label_rows(datasets):
    rows=[]
    for source,ds in datasets.items():
        if hasattr(ds,'rows'):
            for i,row in enumerate(ds.rows):
                label=encode_sample_labels(ds.spec,ds.stage,ds.source,row.observations)
                ds._check_mask_agreement(row,label.valid_label_mask)
                rows.append((source,i,label.target,label.valid_label_mask))
        else:
            for i in range(len(ds)):
                item=ds[i]; rows.append((source,i,item['target'],item['valid_label_mask']))
    return rows

def effective_labels(record,width):
    target=record.target[:width].clone();mask=record.valid_label_mask[:width].clone()
    if 'pseudo_mask' in record.payload:
        pm=record.payload['pseudo_mask'][:width]&~mask
        target[pm]=record.payload['pseudo_target'][:width][pm];mask|=pm
    return target,mask

def record_groups(records,model,width=None):
    groups={};width=model.head.num_classes if width is None else width
    device=next(model.parameters()).device
    for record in records: groups.setdefault((record.source,record.source_stage),[]).append(record)
    for key,rs in groups.items():
        labels=[effective_labels(r,width) for r in rs]
        yield key,rs,torch.stack([r.x for r in rs]).to(device),torch.stack([a for a,_ in labels]).to(device),torch.stack([b for _,b in labels]).to(device)

def masked_mean(values,mask): return (values*mask).sum()/mask.sum().clamp_min(1)

def replay_bce(model,records,width=None):
    total=next(model.parameters()).sum()*0;count=0
    for _,_,x,y,mask in record_groups(records,model,width):
        z=model(x)[:,:y.shape[1]]
        total=total+(F.binary_cross_entropy_with_logits(z,y,reduction='none')*mask).sum();count+=int(mask.sum())
    return total/max(count,1)

class AdditionalMethod(MethodAdapter):
    def __init__(self,config):
        if config.method!=self.name: raise ValueError('adapter/config mismatch')
        self.config=config;self.h=config.values;self.stats={};self.ctx=None
    def on_stage_start(self,ctx): self.ctx=ctx
    def describe(self):
        return {**super().describe(),'hyperparameters':self.config.hyperparameters(),'stats':dict(self.stats),
                'implementation':'20260919 adaptation','amp':False,'gradient_accumulation':False}

class ReplayMethod(AdditionalMethod):
    reservoir=False
    def __init__(self,config):
        super().__init__(config);self.rng=random.Random(self.h['seed']);self.records=[]
        self.memory=ReservoirMemory(self.h['capacity'],reservoir_seed=self.h['seed'],draw_seeds={"unused": self.h["seed"]+1}) if self.reservoir else None
        self.version=0;self.thresholds={};self.teacher=None
    def all_records(self): return self.memory._records if self.reservoir else self.records
    def sample(self,n=None):
        rs=[r for r in self.all_records() if self.ctx.spec.stage_index(r.source_stage)<self.ctx.stage_index]
        return self.rng.sample(rs,min(n or self.h['replay_batch_size'],len(rs)))
    def load_teacher(self,ctx):
        if ctx.stage_index:
            self.teacher=load_frozen_snapshot(ctx.source_checkpoint_path,ctx.spec,device=ctx.device).model
    def post_step(self,model,current):
        if self.reservoir:
            for _,batch in current.batch: self.memory.observe_all_new(records_from_batch(batch))
    def boundary_uniform_memory(self,ctx):
        quotas=[self.h['capacity']//(ctx.stage_index+1)]*(ctx.stage_index+1)
        for j in range(self.h['capacity']%(ctx.stage_index+1)): quotas[j]+=1
        kept=[]
        for j,stage in enumerate(ctx.spec.stage_names[:ctx.stage_index]):
            old=[r for r in self.records if r.source_stage==stage]
            kept.extend(self.rng.sample(old,min(len(old),quotas[j])))
        datasets=ctx.current_dataset_factory()
        indices=[(s,i) for s,ds in datasets.items() for i in range(len(ds))]
        chosen=self.rng.sample(indices,min(quotas[-1],len(indices)))
        kept.extend(record_from_item(datasets[s][i]) for s,i in chosen)
        self.records=kept;self.version+=1
    def propagate(self,model,indices,records,teacher_stage,thresholds):
        changed=[]
        with preserved_eval(model),torch.no_grad():
            for r in records:
                width=model.head.num_classes
                p=model(r.x[None].to(next(model.parameters()).device)).sigmoid()[0].cpu()
                payload=dict(r.payload)
                pm=payload.get('pseudo_mask',torch.zeros_like(r.valid_label_mask)).clone()
                py=payload.get('pseudo_target',torch.zeros_like(r.target)).clone()
                origin=payload.get('teacher_stage',torch.full_like(r.target,-1,dtype=torch.long)).clone()
                valid=allowed_cells(self.ctx.spec,r.source,width)&~r.valid_label_mask&~pm
                for i in indices:
                    if valid[i]:
                        py[i]=float(p[i]>thresholds[i]);pm[i]=True;origin[i]=teacher_stage
                payload.update(pseudo_mask=pm,pseudo_target=py,teacher_stage=origin)
                changed.append(replace(r,payload=payload))
        return changed
    def state_version(self): return self.version+(self.memory.n_seen if self.reservoir else 0)
    def checkpoint_state_dict(self):
        return {'records':[r.to_state() for r in self.records],
                'memory':self.memory.state_dict() if self.reservoir else None,
                'version':self.version,'thresholds':dict(self.thresholds),'algorithm':self.algorithm_state()}
    def algorithm_state(self): return {}
    def checkpoint_runtime_state_dict(self): return {'rng':self.rng.getstate(),'stats':dict(self.stats)}
    def state_dict(self): return {**self.checkpoint_state_dict(),**self.checkpoint_runtime_state_dict()}
    def load_state_dict(self,state):
        if not state:return
        self.records=[MemoryRecord.from_state(r) for r in state['records']]
        if self.reservoir:self.memory.load_state_dict(state['memory'])
        self.version=state['version'];self.thresholds=state['thresholds'];self.rng.setstate(state['rng']);self.stats=state['stats']
        self.restore_algorithm_state(state.get('algorithm',{}))
    def restore_algorithm_state(self,state): pass
    def describe(self):
        rs=self.all_records()
        return {**super().describe(),'uses_replay':True,'uses_current_data_only':False,
          'memory':{'capacity':self.h['capacity'],'records':len(rs),'patients':len({(r.source,r.patient_id) for r in rs}),
                    'sources':dict(Counter(r.source for r in rs)),'stages':dict(Counter(r.source_stage for r in rs)),
                    'tensor_bytes':sum(r.tensor_bytes() for r in rs),
                    'unit':'native 2D image or native 3D scan',
                    'image_tensor_bytes':sum(r.x.numel()*r.x.element_size() for r in rs)},
          'uses_teacher':self.name in ('rclp','rebll'),
          'teacher_tensor_bytes':sum(p.numel()*p.element_size() for p in self.teacher.parameters()) if self.teacher is not None else 0,
          'additional_prediction_parameters':0,
          'state_tensor_bytes':sum(t.numel()*t.element_size() for group in (getattr(self,'counts',{}),getattr(self,'ratios',{})) for t in group.values())}

