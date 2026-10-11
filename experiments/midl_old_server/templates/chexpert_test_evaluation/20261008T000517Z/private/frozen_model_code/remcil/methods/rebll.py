"""RebLL paper equations (3)-(9), including AKD and boundary online relabeling.
Author repository is README-only: this is a paper-based reimplementation.
"""
import math
import torch
import torch.nn.functional as F
from remcil.methods.additional_common import ReplayMethod,allowed_cells,record_groups

def asymmetric_terms(logits,target,gamma,positive):
    p=logits.sigmoid()
    pos=F.softplus(-logits);neg=F.softplus(logits)
    if positive:pos=pos*(1-p).pow(gamma)
    else:neg=neg*p.pow(gamma)
    return target*pos+(1-target)*neg

class RebLL(ReplayMethod):
    name='rebll';reservoir=True
    def on_stage_start(self,ctx):
        super().on_stage_start(ctx);self.load_teacher(ctx)
    def extra_loss(self,model,current):
        width=current.head_size;old=self.teacher.head.num_classes if self.teacher is not None else 0
        gamma=self.h['alpha']*math.log(width)
        cls=current.total*0;kd=current.total*0
        # Original equations sum classes. Mean only over images, then use the
        # protocol source weights. No class-count factor is removed.
        for source,batch in current.batch:
            z=current.source_logits(source);mask=batch.valid_label_mask[:,:width];y=batch.target[:,:width]
            weight=self.ctx.spec.source_sampling.weight(source)
            cls=cls+weight*(asymmetric_terms(z,y,gamma,True)*mask).sum()/z.shape[0]
            if old:
                with torch.no_grad():q=self.teacher(batch.x).sigmoid()
                permitted=allowed_cells(self.ctx.spec,source,old,z.device)[:old][None,:].expand(z.shape[0],-1)
                kd=kd+weight*(asymmetric_terms(z[:,:old],q,gamma,True)*permitted).sum()/z.shape[0]
        replay=cls*0;records=self.sample()
        if records:
            for _,rs,x,y,mask in record_groups(records,model,old):
                z=model(x)[:,:old]
                replay=replay+(asymmetric_terms(z,y,self.h['beta']*math.log(width),False)*mask).sum()/len(records)
        objective=self.h['lambda_akd']*cls+(1-self.h['lambda_akd'])*kd+self.h['lambda_er']*replay
        self.stats.update(classification=float(cls.detach()),akd=float(kd.detach()),memory_loss=float(replay.detach()),gamma=gamma)
        # Replace the core BCE explicitly; do not combine an extra BCE objective.
        return objective-current.total
    def on_stage_end(self,ctx):
        width=ctx.model.head.num_classes;old=self.teacher.head.num_classes if self.teacher is not None else 0
        thresholds={i:self.h['pseudo_threshold'] for i in range(width)}
        old_rs=[r for r in self.memory._records if r.source_stage!=ctx.stage]
        new_rs=[r for r in self.memory._records if r.source_stage==ctx.stage]
        if old:
            old_rs=self.propagate(ctx.model,range(old,width),old_rs,ctx.stage_index,thresholds)
            new_rs=self.propagate(self.teacher,range(old),new_rs,ctx.stage_index-1,thresholds)
        bykey={(r.source,r.sample_id):r for r in old_rs+new_rs}
        self.memory._records=[bykey[(r.source,r.sample_id)] for r in self.memory._records]
        self.version+=1
        self.stats['propagated_cells']=sum(int(r.payload.get('pseudo_mask',torch.zeros(0,dtype=torch.bool)).sum()) for r in self.memory._records)
    def describe(self):
        return {**super().describe(),'implementation':'paper-based reimplementation','reduction':'sum valid class terms / images; protocol source weights; Eq9 coefficients exact'}
