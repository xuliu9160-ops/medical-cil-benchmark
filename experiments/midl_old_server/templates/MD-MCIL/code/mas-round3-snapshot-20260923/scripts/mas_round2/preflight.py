"""Queue-only native-input qualification; no test cohort and no formal updates."""
import argparse,copy,json,time,gc
from pathlib import Path
from types import SimpleNamespace
import torch
from run import verify_release
from remcil.training.runner import RunPlan,ContinualRunner,_write_json
from remcil.training.checkpoint import load_checkpoint
from remcil.training.rng import restore_rng_state
from remcil.training.stage_transition import prepare_model_for_stage
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.engine import mixed_train_step
from remcil.methods.mas import MAS,MASConfig
from remcil.methods.mas_mechanism import MechanismMAS,module_group
from remcil.methods.mas_compact import CompactMAS

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--gpu',type=int,required=True);a=p.parse_args();verify_release(a.study)
    expected_gpu={0:'NVIDIA RTX 4000 Ada Generation',1:'NVIDIA RTX PRO 4500 Blackwell'}[a.gpu]
    assert torch.cuda.get_device_name(0)==expected_gpu,(torch.cuda.get_device_name(0),expected_gpu)
    plan=RunPlan.from_json(a.study/'configs/C0.json');provider=plan.build_provider();provider.assert_formal_ready();provider.preflight_quarantine()
    cfg=json.loads((a.study/'suite.json').read_text());src=load_checkpoint(cfg['T0_complete'],plan.spec,expected_kind='resume',expected_stage='T0');assert src.model_state_sha256==json.loads((a.study/'initialization/source_hashes.json').read_text())['T0']['model_state_sha256']
    result=[];start=time.monotonic()
    for v in (['C0','C1','C2','C3'] if a.gpu==0 else ['S-CXR','S-CT','S-Both']):
        restore_rng_state(src.rng_state);model=copy.deepcopy(src.model).to('cuda');prepare_model_for_stage(model,plan.spec,'T1');m=CompactMAS(v);m.migrate(src.method_state);r=ContinualRunner(plan.spec,plan.config,provider,m,protocol_path=plan.protocol_path,data_config=plan.data)
        restore_rng_state(src.rng_state);opt=build_optimizer(model,plan.config.optimizer);sched=build_scheduler(opt,r._scheduler_config(604));ctx=SimpleNamespace(model=model,stage='T1',stage_index=1,device=torch.device('cuda:0'),output_dir=a.study/'evidence'/('preflight_gpu'+str(a.gpu))/v,scheduler=sched,total_steps=6040);m.on_stage_start(ctx)
        oldnew={n:p.detach()[6:].clone() for n,p in model.named_parameters() if n.startswith('head.')};loader=iter(r._build_loader('T1',0));losses=[]
        for _ in range(2):
            step=mixed_train_step(model,next(loader),opt,plan.spec,stage='T1',extra_loss_fn=m.extra_loss,step_adapter=m);sched.step();losses.append({'supervised':step.current_loss,'regularizer':step.extra_loss})
        grads={}
        for n,q in model.named_parameters():grads[module_group(n)]=grads.get(module_group(n),0.)+(float(q.grad.double().square().sum()) if q.grad is not None else 0.)
        for prefix in ['tokenizer_2d','tokenizer_3d','backbone','head']:
            relevant=[x for k,x in grads.items() if prefix in k];assert relevant and sum(relevant)>0,(prefix,grads)
        assert any(not torch.equal(q.detach()[6:],oldnew[n]) for n,q in model.named_parameters() if n in oldnew)
        check={}
        if v in ['C0','C1']:
            old=MAS(MASConfig()) if v=='C0' else MechanismMAS('M1');old.load_state_dict(src.method_state);old.on_stage_start(ctx)
            x=old.extra_loss(model,None);y=m.extra_loss(model,None);gx=torch.autograd.grad(x,list(model.parameters()));gy=torch.autograd.grad(y,list(model.parameters()));assert torch.allclose(x,y,atol=1e-5,rtol=2e-4)
            for xx,yy in zip(gx,gy):assert torch.allclose(xx,yy,atol=1e-5,rtol=2e-4)
            check={'loss_absolute_error':float(abs(x-y)),'gradient_max_absolute_error':max(float((xx-yy).abs().max()) for xx,yy in zip(gx,gy)),'atol':1e-5,'rtol':2e-4};del old,x,y,gx,gy
        result.append({'variant':v,'steps':2,'losses':losses,'gradient_squared_norms':grads,'new_head_changed':True,'comparison':check})
        del model,m,r,opt,sched,ctx,loader;gc.collect();torch.cuda.empty_cache()
    _write_json(a.study/'evidence'/('preflight_gpu'+str(a.gpu)+'.json'),{'status':'COMPLETED','GPU':torch.cuda.get_device_name(0),'physical_gpu':a.gpu,'results':result,'seconds':time.monotonic()-start,'scope':'T1 training batches only; S entries test same compact penalty engine, actual T2 replacement additionally checked by boundary job'})
if __name__=='__main__':main()
