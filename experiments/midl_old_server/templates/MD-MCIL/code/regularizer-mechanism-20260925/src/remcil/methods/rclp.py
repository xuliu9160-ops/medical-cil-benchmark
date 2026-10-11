"""Full RCLP: forward/backward propagation, replay mask and token distillation."""
import math
import numpy as np
import torch
import torch.nn.functional as F
from remcil.methods.additional_common import ReplayMethod,allowed_cells,record_groups,masked_mean,preserved_eval


def features(model,x,fraction):
    # Paper: intermediate 12/16 depth. Fixed shared ViT block 9/12 before CLS
    # pooling; CT remains its native 7x7x7 token grid. Student stays differentiable.
    index=max(0,math.ceil(len(model.backbone.blocks)*fraction)-1)
    from torch.utils.checkpoint import checkpoint
    tokens=model._route(x)
    cls=model.backbone.cls_token.expand(x.shape[0],-1,-1)+model.backbone.cls_pos_embed
    tokens=torch.cat([cls,tokens],dim=1)
    for block in model.backbone.blocks[:index+1]:
        if torch.is_grad_enabled():
            tokens=checkpoint(block,tokens,use_reentrant=False,preserve_rng_state=True)
        else:tokens=block(tokens)
    return tokens[:,1:]



def best_f1_threshold(probability,target):
    p=np.asarray(probability,dtype=np.float32);y=np.asarray(target,dtype=np.float64)
    order=np.argsort(p,kind='stable');p=p[order];y=y[order]
    grid=np.arange(0,1.0001,.0001).astype(np.float32)
    drop=np.searchsorted(p,grid,side='right')
    prefix=np.r_[0,np.cumsum(y)];tp=prefix[-1]-prefix[drop];pred=len(p)-drop
    f1=2*tp/np.maximum(pred+prefix[-1],1)
    return float(grid[np.argmax(f1)])

class RCLP(ReplayMethod):
    name='rclp'
    def on_stage_start(self,ctx):
        super().on_stage_start(ctx);self.load_teacher(ctx)
    def extra_loss(self,model,current):
        if self.teacher is None:return None
        old=self.teacher.head.num_classes;cur=current.total*0;fdcur=cur*0
        for source,batch in current.batch:
            z=current.source_logits(source);y=batch.target[:,:current.head_size].clone();mask=batch.valid_label_mask[:,:current.head_size].clone()
            with torch.no_grad():q=self.teacher(batch.x).sigmoid()
            allow=allowed_cells(self.ctx.spec,source,old,z.device)[:old][None,:].expand(z.shape[0],-1)&~mask[:,:old]
            threshold=z.new_tensor([self.thresholds[i] for i in range(old)])[None,:]
            y[:,:old]=torch.where(allow,(q>threshold).float(),y[:,:old]);mask[:,:old]|=allow
            weight=self.ctx.spec.source_sampling.weight(source)
            cur=cur+weight*masked_mean(F.binary_cross_entropy_with_logits(z,y,reduction='none'),mask)
            student=features(model,batch.x,self.h['feature_layer_fraction'])
            with torch.no_grad():teacher=features(self.teacher,batch.x,self.h['feature_layer_fraction'])
            fdcur=fdcur+weight*F.mse_loss(student,teacher)
        records=self.sample();replay=cur*0;fdreplay=cur*0;num=0
        for _,rs,x,y,mask in record_groups(records,model,old):
            z=model(x)[:,:old]
            replay=replay+(F.binary_cross_entropy_with_logits(z,y,reduction='none')*mask).sum();num+=int(mask.sum())
            student=features(model,x,self.h['feature_layer_fraction'])
            with torch.no_grad():teacher=features(self.teacher,x,self.h['feature_layer_fraction'])
            fdreplay=fdreplay+len(rs)/len(records)*F.mse_loss(student,teacher)
        replay=replay/max(num,1)
        fd=(fdcur+fdreplay)/2
        objective=(cur+replay)/2+self.h['feature_strength']*fd
        self.stats.update(propagated_current_loss=float(cur.detach()),replay_loss=float(replay.detach()),feature_distillation=float(fd.detach()))
        return objective-current.total
    def on_stage_end(self,ctx):
        width=ctx.model.head.num_classes;old=self.teacher.head.num_classes if self.teacher is not None else 0
        new_indices=list(range(old,width));pred={i:[] for i in new_indices};truth={i:[] for i in new_indices}
        loaders=ctx.current_dev_loader_factory()
        if not loaders:raise RuntimeError('RCLP requires stage-local development data for class thresholds')
        with preserved_eval(ctx.model),torch.no_grad():
            for source,loader in loaders.items():
                for batch in loader:
                    p=ctx.model(batch.x.to(ctx.device)).sigmoid().cpu()
                    for i in new_indices:
                        valid=batch.valid_label_mask[:,i].cpu()
                        if i not in ctx.spec.supervised_class_indices(ctx.stage,source):continue
                        pred[i].extend(p[:,i][valid].tolist());truth[i].extend(batch.target[:,i].cpu()[valid].tolist())
        for i in new_indices:
            if not pred[i]:raise RuntimeError(f'no legal development labels for class {i}')
            self.thresholds[i]=best_f1_threshold(pred[i],truth[i])
        self.boundary_uniform_memory(ctx)
        old_rs=[r for r in self.records if r.source_stage!=ctx.stage]
        new_rs=[r for r in self.records if r.source_stage==ctx.stage]
        if old:
            new_rs=self.propagate(self.teacher,range(old),new_rs,ctx.stage_index-1,self.thresholds)
            old_rs=self.propagate(ctx.model,range(old,width),old_rs,ctx.stage_index,self.thresholds)
        self.records=old_rs+new_rs;self.version+=1
        self.stats['propagated_cells']=sum(int(r.payload.get('pseudo_mask',torch.zeros(0,dtype=torch.bool)).sum()) for r in self.records)
