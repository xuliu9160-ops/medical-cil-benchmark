"""ER-MIR (score = post-virtual-loss minus pre-virtual-loss)."""
import torch
import torch.nn.functional as F
from torch.func import functional_call
from remcil.methods.additional_common import ReplayMethod,preserved_eval,record_groups,replay_bce

@torch.no_grad()
def interference_scores(model,records,virtual):
    """Parameters are external; formal buffers/RNG/modes are restored unchanged."""
    scores={}
    with preserved_eval(model):
        for offset in range(0,len(records),4):
            for _,rs,x,y,mask in record_groups(records[offset:offset+4],model):
                before=model(x)
                after=functional_call(model,virtual,(x,))
                b=(F.binary_cross_entropy_with_logits(before,y,reduction='none')*mask).sum(1)/mask.sum(1).clamp_min(1)
                a=(F.binary_cross_entropy_with_logits(after,y,reduction='none')*mask).sum(1)/mask.sum(1).clamp_min(1)
                for r,s in zip(rs,a-b): scores[(r.source,r.sample_id)]=float(s)
    return [scores[(r.source,r.sample_id)] for r in records]

class MIR(ReplayMethod):
    name='mir';reservoir=True
    def extra_loss(self,model,current):
        candidates=self.sample(self.h['candidates'])
        if not candidates:return None
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        grads=torch.autograd.grad(current.total,[p for _,p in named],retain_graph=True,allow_unused=True)
        lrs={id(p):group['lr'] for group in self.ctx.optimizer.param_groups for p in group['params']}
        virtual={n:p.detach() if g is None else p.detach()-lrs[id(p)]*g.detach() for (n,p),g in zip(named,grads)}
        scores=interference_scores(model,candidates,virtual)
        order=sorted(range(len(scores)),key=lambda i:(-scores[i],i))[:self.h['replay_batch_size']]
        selected=[candidates[i] for i in order]
        self.stats.update(last_max_score=max(scores),last_selected_scores=[scores[i] for i in order])
        self.stats['retrieval_steps']=self.stats.get('retrieval_steps',0)+1
        self.stats['candidate_forwards']=self.stats.get('candidate_forwards',0)+2*len(candidates)
        del virtual,grads
        return replay_bce(model,selected)
