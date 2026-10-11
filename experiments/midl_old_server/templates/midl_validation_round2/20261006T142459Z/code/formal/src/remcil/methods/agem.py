"""A-GEM: memory reference gradient and one half-space projection, no ER loss."""
import torch
from remcil.methods.additional_common import ReplayMethod,replay_bce

def project_gradient(gradient,reference):
    dot=sum((g*r).sum() for g,r in zip(gradient,reference))
    norm=sum(r.square().sum() for r in reference)
    if norm.item()==0 or dot.item()>=0:return gradient,float(dot),float(norm),False
    return [g-dot/norm*r for g,r in zip(gradient,reference)],float(dot),float(norm),True

class AGEM(ReplayMethod):
    name='agem'
    def extra_loss(self,model,current):
        records=self.sample();self._reference=None
        if records:
            params=[p for p in model.parameters() if p.requires_grad]
            loss=replay_bce(model,records)
            grads=torch.autograd.grad(loss,params,allow_unused=True)
            self._reference=[torch.zeros_like(p) if g is None else g.detach() for p,g in zip(params,grads)]
            self.stats['reference_loss']=float(loss.detach())
            self.stats['reference_steps']=self.stats.get('reference_steps',0)+1
        return None
    @torch.no_grad()
    def before_optimizer_step(self,model,current):
        if self._reference is None:return
        params=[p for p in model.parameters() if p.requires_grad]
        g=[torch.zeros_like(p) if p.grad is None else p.grad for p in params]
        projected,dot,norm,changed=project_gradient(g,self._reference)
        if changed:
            for p,new in zip(params,projected):p.grad=new
            self.stats['projected_steps']=self.stats.get('projected_steps',0)+1
        self.stats.update(last_inner_product=dot,last_reference_norm=norm,
                          last_projected_inner_product=float(sum((g*r).sum() for g,r in zip(projected,self._reference))))
        self._reference=None
    def on_stage_end(self,ctx):self.boundary_uniform_memory(ctx)
    def describe(self):
        return {**super().describe(),'optimizer_adaptation':'original gradient projection followed by common AdamW; no SGD monotonic loss guarantee'}
