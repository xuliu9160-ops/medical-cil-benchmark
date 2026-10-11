"""SI: unregularized task path integral, actual displacement, cumulative anchor."""
import torch
from remcil.methods.additional_common import AdditionalMethod

class SI(AdditionalMethod):
    name='si'
    def __init__(self,config):
        super().__init__(config);self.anchor={};self.omega={};self.path={};self.active_stage=None
    def on_stage_start(self,ctx):
        super().on_stage_start(ctx)
        resume=self.active_stage==ctx.stage
        for n,p in ctx.model.named_parameters():
            if n not in self.anchor:
                self.anchor[n]=p.detach().clone();self.omega[n]=torch.zeros_like(p);self.path[n]=torch.zeros_like(p)
            elif self.anchor[n].shape!=p.shape:
                old=self.anchor[n].shape
                slices=tuple(slice(0,x) for x in old)
                a=p.detach().clone();a[slices]=self.anchor[n].to(p.device)
                o=torch.zeros_like(p);o[slices]=self.omega[n].to(p.device)
                self.anchor[n]=a;self.omega[n]=o;self.path[n]=torch.zeros_like(p)
            for state in (self.anchor,self.omega,self.path):state[n]=state[n].to(p.device)
            if not resume:self.path[n].zero_()
        self.active_stage=ctx.stage
    def extra_loss(self,model,current):
        named=[(n,p) for n,p in model.named_parameters() if p.requires_grad]
        grads=torch.autograd.grad(current.total,[p for _,p in named],allow_unused=True,retain_graph=True)
        self._before={n:p.detach().clone() for n,p in named}
        self._task_grad={n:(g.detach() if g is not None else None) for (n,p),g in zip(named,grads)}
        penalty=sum((self.omega[n]*(p-self.anchor[n]).square()).sum() for n,p in named)
        self.stats['last_penalty']=float(penalty.detach())
        return self.h['strength']*penalty
    @torch.no_grad()
    def post_step(self,model,current):
        change=0.
        for n,p in model.named_parameters():
            g=self._task_grad.get(n)
            if g is not None:
                term=-g*(p-self._before[n]);self.path[n].add_(term);change+=float(term.sum())
        self.stats['path_steps']=self.stats.get('path_steps',0)+1
        self.stats['last_path_contribution']=change
        self._before={};self._task_grad={}
    @torch.no_grad()
    def on_stage_end(self,ctx):
        for n,p in ctx.model.named_parameters():
            # Official pathint protocols.py: relu(previous + normalized path).
            self.omega[n].add_(self.path[n]/((p-self.anchor[n]).square()+self.h['damping'])).clamp_min_(0)
            self.anchor[n].copy_(p);self.path[n].zero_()
        self.stats['importance_sum']=sum(float(v.sum()) for v in self.omega.values())
        self.active_stage=None
    def state_dict(self):
        return {k:{n:v.detach().cpu().clone() for n,v in getattr(self,k).items()} for k in ('anchor','omega','path')}|{'active_stage':self.active_stage,'stats':dict(self.stats)}
    def load_state_dict(self,state):
        if state:
            for k in ('anchor','omega','path'):setattr(self,k,{n:v.clone() for n,v in state[k].items()})
            self.active_stage=state['active_stage'];self.stats=dict(state['stats'])
    def describe(self):
        return {**super().describe(),'uses_parameter_importance':True,'uses_current_data_only':False,
                'importance':'path integral of task gradient times actual AdamW displacement',
                'state_tensor_bytes':sum(v.numel()*v.element_size() for s in (self.anchor,self.omega,self.path) for v in s.values())}
