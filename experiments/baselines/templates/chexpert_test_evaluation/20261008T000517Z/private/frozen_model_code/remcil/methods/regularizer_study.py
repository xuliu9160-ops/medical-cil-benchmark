"""Isolated study adapters: unchanged estimators, sparse analytical diagnostics."""
import json,time
from dataclasses import replace
from pathlib import Path
import torch
from remcil.methods.ewc import EWC,EWCConfig
from remcil.methods.mas import MAS,MASConfig
from remcil.methods.si import SI
from remcil.methods.additional_common import config_for

def module(n):return n.split('.')[0]

def sqrt_preserve(values):
    total=sum(float(v.double().sum()) for v in values.values())
    denom=sum(float(v.double().sqrt().sum()) for v in values.values())
    scale=total/denom if denom else 0.
    return {n:v.sqrt()*scale for n,v in values.items()}

@torch.no_grad()
def reg_gradients(method,model):
    out={n:torch.zeros_like(p) for n,p in model.named_parameters()}
    if isinstance(method,SI):
        omega=getattr(method,'effective',method.omega)
        for n,p in model.named_parameters():
            if n in omega:out[n]=2*method.h['strength']*omega[n]*(p-method.anchor[n])
    else:
        entries=method._active_entries if isinstance(method,EWC) else (() if method._active_entry is None else (method._active_entry,))
        scale=method.config.lambda_ewc if isinstance(method,EWC) else 2*method.config.lambda_mas
        for e in entries:
            for n,a in e.anchor.values.items():
                sl=tuple(slice(0,x) for x in a.shape)
                out[n][sl]+=scale*e.importance.values[n]*(dict(model.named_parameters())[n][sl]-a)
    return out

@torch.no_grad()
def gradient_summary(reg,task):
    result={}
    for g in ['all']+sorted({module(n) for n in reg}):
        rn=tn=dot=0.
        for n,r in reg.items():
            if g!='all' and module(n)!=g:continue
            t=task.get(n)
            if t is None:t=torch.zeros_like(r)
            rn+=float(r.double().square().sum());tn+=float(t.double().square().sum());dot+=float((r.double()*t.double()).sum())
        result[g]={'reg_norm':rn**.5,'task_norm':tn**.5,'rho':rn**.5/(tn**.5+1e-12),'cosine':dot/(rn*tn)**.5 if rn*tn else None}
    return result

class Diagnostics:
    variant='original'
    def emit(self,event,**data):
        if not getattr(self,'diagnostics',True):return
        p=Path(self.ctx.output_dir)/'diagnostics/events.jsonl';p.parent.mkdir(parents=True,exist_ok=True)
        with p.open('a') as f:f.write(json.dumps(dict(event=event,stage=self.ctx.stage,step=self.ctx.scheduler.current_step,**data),allow_nan=False)+'\n')
    def on_stage_start(self,ctx):
        self.ctx=ctx;super().on_stage_start(ctx)
        if isinstance(self,EWC) and self.variant=='sqrt' and self._active_entries:
            self._active_entries=tuple(replace(e,importance=replace(e.importance,values=sqrt_preserve(e.importance.values))) for e in self._active_entries)
        if isinstance(self,SI):self.effective=self.omega
        self._loop_start=time.monotonic()
    def before_optimizer_step(self,model,current):
        step=self.ctx.scheduler.current_step+1
        if step not in {1,10,100,self.ctx.steps_per_epoch*self.ctx.epochs}:return
        reg=reg_gradients(self,model)
        task={n:(p.grad.detach()-reg[n] if p.grad is not None else -reg[n]) for n,p in model.named_parameters()}
        self.emit('gradient',optimizer_step=step,modules=gradient_summary(reg,task))
    def on_stage_end(self,ctx):
        if isinstance(self,SI) and self.h['strength']:
            n=neg=clip=small=0;ds=0.
            for name,p in ctx.model.named_parameters():
                w=self.path[name];d=(p.detach()-self.anchor[name]).square();v=self.omega[name]+w/(d+self.h['damping'])
                n+=w.numel();neg+=int((w<0).sum());clip+=int((v<0).sum());small+=int((d<.01*self.h['damping']).sum());ds+=float(d.double().sum())
            self.emit('si_path',negative_path_fraction=neg/n,clipped_after_sum_fraction=clip/n,fraction_damping_dominated=small/n,mean_net_square_over_damping=ds/n/self.h['damping'])
        if ctx.device.type=='cuda':torch.cuda.synchronize()
        start=time.monotonic();super().on_stage_end(ctx)
        if ctx.device.type=='cuda':torch.cuda.synchronize()
        self.emit('consolidation',importance_seconds=time.monotonic()-start,estimator_unchanged=True)
    def describe(self):
        d=super().describe();d['hyperparameters']={**d['hyperparameters'],'study_variant':self.variant};d['study']='regularizer_mechanism_20260925';return d

class StudyEWC(Diagnostics,EWC):pass
class StudyMAS(Diagnostics,MAS):pass
class StudySI(Diagnostics,SI):
    def extra_loss(self,model,current):
        if not self.h['strength']:return None
        return super().extra_loss(model,current)
    def post_step(self,model,current):
        if self.h['strength']:super().post_step(model,current)
    def on_stage_end(self,ctx):
        if self.h['strength']:super().on_stage_end(ctx)

def build(method,strength,variant='original',diagnostics=True):
    m=StudyEWC(EWCConfig(strength)) if method=='ewc' else StudyMAS(MASConfig(strength)) if method=='mas' else StudySI(config_for('si',strength=strength,damping=.1))
    m.variant=variant;m.diagnostics=diagnostics;return m
