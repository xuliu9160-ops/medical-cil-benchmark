"""AAAI 2025 RLDAM + WRU, paper objective (Eq4-6, Appendix E.2).
Equal positive/negative class margins follow paper section 4 and author code;
WRU retains original counts, greedily retaining positive/negative ratios.
"""
import torch
import torch.nn.functional as F
from remcil.methods.additional_common import ReplayMethod,dataset_label_rows,record_from_item,record_groups


def reweighted_margin_loss(z,y,mask,counts,strength=1.,power=.25):
    terms=[]
    for c in range(z.shape[1]):
        pos=mask[:,c]&(y[:,c]==1);neg=mask[:,c]&(y[:,c]==0)
        if not pos.any() or not neg.any():continue  # author implementation excludes undefined batch pairs
        if counts[c,0]<=0 or counts[c,1]<=0:continue
        margin=strength/counts[c,0].to(z.device).pow(power)
        # Exact algebraic reduction of all positive-negative Cartesian pairs.
        terms.append(F.softplus(margin-z[pos,c]).mean()+F.softplus(margin+z[neg,c]).mean())
    return torch.stack(terms).mean() if terms else z.sum()*0


def wru_select(target,mask,size,rng,candidates=200,target_ratio=None,remove=False):
    pos=(target==1)&mask;neg=(target==0)&mask
    counts=torch.stack([pos.sum(0),neg.sum(0)],1).float()
    valid=counts.sum(1)>0
    ratio=counts[:,0]/counts[:,1].clamp_min(.01) if target_ratio is None else target_ratio
    available=list(range(len(target)))
    if size>=len(available):return available
    selected=available.copy() if remove else []
    cp=pos.sum(0).float() if remove else torch.zeros(target.shape[1])
    cn=neg.sum(0).float() if remove else torch.zeros(target.shape[1])
    for _ in range(len(target)-size if remove else size):
        pool=rng.sample(available,min(candidates,len(available)))
        sign=-1 if remove else 1
        rp=cp[None,:]+sign*pos[pool].float();rn=cn[None,:]+sign*neg[pool].float()
        gap=((rp/(rn+.01))-ratio[None,:]).abs()[:,valid].mean(1)
        idx=pool[int(gap.argmin())]
        cp+=sign*pos[idx];cn+=sign*neg[idx];available.remove(idx)
        if remove:selected.remove(idx)
        else:selected.append(idx)
    return selected

class RLDAM(ReplayMethod):
    name='rldam'
    def __init__(self,config):
        super().__init__(config);self.counts={};self.ratios={}
    def on_stage_start(self,ctx):
        super().on_stage_start(ctx)
        if ctx.stage not in self.counts:
            rows=dataset_label_rows(ctx.current_dataset_factory())
            y=torch.stack([r[2] for r in rows]);mask=torch.stack([r[3] for r in rows])
            count=torch.stack([((y==1)&mask).sum(0),((y==0)&mask).sum(0)],1).float()
            self.counts[ctx.stage]=count;self.ratios[ctx.stage]=count[:,0]/count[:,1].clamp_min(.01)
            self.version+=1
    def loss(self,z,y,mask,stage):
        return reweighted_margin_loss(z,y,mask,self.counts[stage],self.h['margin_strength'],self.h['margin_power'])
    def extra_loss(self,model,current):
        cur=current.total*0
        for source,batch in current.batch:
            z=current.source_logits(source)
            cur=cur+self.ctx.spec.source_sampling.weight(source)*self.loss(z,batch.target[:,:current.head_size],batch.valid_label_mask[:,:current.head_size],self.ctx.stage)
        groups={}
        for (_,stage),rs,x,y,mask in record_groups(self.sample(),model):
            groups.setdefault(stage,[]).append((model(x),y,mask))
        replay=cur*0
        for stage,parts in groups.items():
            z=torch.cat([a for a,_,_ in parts]);y=torch.cat([b for _,b,_ in parts]);mask=torch.cat([c for _,_,c in parts])
            replay=replay+self.loss(z,y,mask,stage)
        self.stats.update(current_rldam=float(cur.detach()),replay_rldam=float(replay.detach()))
        self.stats['nonzero_replay_steps']=self.stats.get('nonzero_replay_steps',0)+int(float(replay.detach())>0)
        return cur+replay-current.total
    def on_stage_end(self,ctx):
        quota=self.h['capacity']//(ctx.stage_index+1);kept=[]
        for stage in ctx.spec.stage_names[:ctx.stage_index]:
            records=[r for r in self.records if r.source_stage==stage]
            if records:
                y=torch.stack([r.target for r in records]);mask=torch.stack([r.valid_label_mask for r in records])
                inds=wru_select(y,mask,quota,self.rng,self.h['wru_candidates'],self.ratios[stage],remove=True)
                kept.extend(records[i] for i in inds)
        datasets=ctx.current_dataset_factory();rows=dataset_label_rows(datasets)
        y=torch.stack([r[2] for r in rows]);mask=torch.stack([r[3] for r in rows])
        inds=wru_select(y,mask,quota,self.rng,self.h['wru_candidates'],self.ratios[ctx.stage])
        for i in inds:
            source,index,_,_=rows[i];kept.append(record_from_item(datasets[source][index]))
        self.records=kept;self.version+=1
        self.stats['wru_selections']=self.stats.get('wru_selections',0)+len(inds)
    def algorithm_state(self):return {'counts':self.counts,'ratios':self.ratios}
    def restore_algorithm_state(self,state):
        self.counts=state.get('counts',{});self.ratios=state.get('ratios',{})
    def describe(self):
        return {**super().describe(),'objective_version':'paper Eq4-6 + Appendix E.2 Eq26; no author-code buffer-size attenuation',
                'margin_version':'equal positive/negative margins C / positive_count**.25 (paper section4)',
                'state_counts':{k:v.tolist() for k,v in self.counts.items()}}
