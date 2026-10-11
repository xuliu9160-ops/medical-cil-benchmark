"""Bounded CPU structural tests; GPU checks only through predecessor-gated queue."""
import copy,json,tempfile
from pathlib import Path
from types import SimpleNamespace
import torch
from separate import *
from remcil.training.runner import _write_json
from remcil.models.config import ModelConfig,EncoderConfig,Tokenizer2DConfig,Tokenizer3DConfig
from remcil.protocol import ProtocolSpec
from remcil.data.synthetic import SyntheticSourceDataset,build_mixed_stage_loader
from remcil.regularization.estimate import accumulate_per_sample_gradients,abs_transform
from remcil.methods.mas import squared_output_norm

ROOT=Path('@WORKSPACE@/MD-MCIL');SUITE=ROOT/'independent_runs/unified_vs_separate_20260919'

def cpu():
    torch.set_num_threads(1);checks=[]
    spec=ProtocolSpec.from_json(ROOT/'data/benchmark_v0.2.0/protocol.json')
    cfg=ModelConfig(EncoderConfig(32,2,4,2.),Tokenizer2DConfig((16,16),(4,4),1,32),Tokenizer3DConfig((8,8,8),(4,4,4),1,32),2027)
    sizes={'native_2d':5,'native_3d':19};bs={'native_2d':3,'native_3d':4}
    ds={s:SyntheticSourceDataset(spec,'T0',s,(1,16,16) if s=='native_2d' else (1,8,8,8),sizes[s],1) for s in spec.source_names}
    for epoch in (0,1,9):
        seed=epoch_order_seed(2027,epoch);mixed=build_mixed_stage_loader(spec,ds,bs,data_order_seed=seed)
        expected={s:[] for s in spec.source_names}
        for batch in mixed:
            for s,b in batch:expected[s].append([int(x.rsplit('s',1)[-1]) for x in b.provenance.sample_id])
        for i,s in enumerate(spec.source_names):assert cil_indices(sizes[s],bs[s],len(mixed),source_order_seed(seed,i,2))==expected[s]
    checks.append('CIL reconstruction exactly matches original mixed DataLoader across cycles/short tails/epochs')
    models={s:SourceModel(build_initial_model(cfg,6,2027,2027),s,spec.evaluation_class_indices('T0',s)) for s in spec.source_names}
    a,b=models.values();assert not {p.data_ptr() for p in a.parameters()} & {p.data_ptr() for p in b.parameters()}
    for n,p in a.named_parameters():
        if n in dict(b.named_parameters()):assert torch.equal(p,dict(b.named_parameters())[n])
    checks.append('independent parameter storage with exactly matching scratch backbone/head initial tensors')
    methods={};optimizers={}
    for s,model in models.items():
        x=ds[s][0]['x'].unsqueeze(0);wrong=ds['native_3d' if s=='native_2d' else 'native_2d'][0]['x'].unsqueeze(0)
        try:model(wrong);raise AssertionError('accepted wrong source')
        except ValueError:pass
        z=model(x);invalid=[i for i in range(6) if i not in model.valid];assert not z[:,invalid].any()
        method=MAS(MASConfig());methods[s]=method
        plan=SimpleNamespace(spec=spec,config=SimpleNamespace(batch_size=bs))
        ctx=mas_context(model,plan,s,'T0',method,ds[s],torch.device('cpu'));before=model_state_sha256(model.state_dict());method.on_stage_end(ctx)
        assert before==model_state_sha256(model.state_dict())
        for entry in method.state:
            for name,value in entry.importance.values.items():
                if name.startswith('head.') and invalid:assert not value[invalid].any()
        method.on_stage_start(ctx)
        opt=build_optimizer(model,__import__('remcil.training.config',fromlist=['OptimizerConfig']).OptimizerConfig())
        optimizers[s]=opt;batch=next(iter(build_source_loader(ds[s],bs[s],shuffle=False)))
        z=model(batch.x);t,m=prefix_slice_labels(batch.target,batch.valid_label_mask,6);loss=.5*masked_bce_with_logits(z,t,m)
        opt.zero_grad();loss.backward();opt.step()
        st=cpu_tree(method.state_dict());restored=MAS(MASConfig());restored.load_state_dict(st);restored.on_stage_start(ctx)
        assert torch.equal(method.extra_loss(model,None),restored.extra_loss(model,None))
        # Roundtrip optimizer/model/RNG then identical next update.
        clone=SourceModel(build_initial_model(cfg,6,2027,2027),s,model.valid);clone.load_state_dict(copy.deepcopy(model.state_dict()))
        opt2=build_optimizer(clone,__import__('remcil.training.config',fromlist=['OptimizerConfig']).OptimizerConfig());opt2.load_state_dict(copy.deepcopy(opt.state_dict()))
        for mo,op in ((model,opt),(clone,opt2)):
            op.zero_grad();(.5*masked_bce_with_logits(mo(batch.x),t,m)).backward();op.step()
        assert model_state_sha256(model.state_dict())==model_state_sha256(clone.state_dict())
        model.expand(10,spec.evaluation_class_indices('T1',s));ctx.stage='T1';method.on_stage_start(ctx)
        assert method.extra_loss(model,None) is not None
    checks+=['2D and native 3D tensor forward, wrong-source rejection and invalid-output zero Jacobian',
      'original MAS estimation/anchor preserves model and invalid head importance is exactly zero',
      'MAS state restore, head expansion and optimizer roundtrip produce identical continuation']
    assert methods['native_2d'].state is not methods['native_3d'].state
    assert optimizers['native_2d'] is not optimizers['native_3d']
    try:gate(SUITE);raise AssertionError('gate opened without closures')
    except (RuntimeError,FileNotFoundError):pass
    assert not torch.cuda.is_initialized();checks.append('missing predecessor closure fails closed; CUDA never initialized')
    _write_json(SUITE/'evidence/cpu_checks.json',{'status':'PASS','checks':checks,'count':len(checks),'cuda_initialized':False})
    print(json.dumps(checks))


def gpu():
    gate(SUITE);verify_freeze(SUITE);suite=json.loads((SUITE/'suite.json').read_text());rows=[]
    for cfg in suite['jobs']:
        plan=RunPlan.from_json(cfg['plan']);configure_runtime(plan.config);source=cfg['source'];stage=list(cfg['streams'])[0]
        provider=plan.build_provider();ds=source_dataset(provider,source,stage,cfg['method']=='joint');model=make_model(plan,source,stage).cuda()
        opt=build_optimizer(model,plan.config.optimizer);batch=to_model(model,collate_source_batch([ds[i] for i in range(plan.config.batch_size[source])]))
        torch.cuda.reset_peak_memory_stats()
        for _ in range(2):
            opt.zero_grad();z=model(batch.x);t,m=prefix_slice_labels(batch.target,batch.valid_label_mask,z.shape[1]);loss=.5*masked_bce_with_logits(z,t,m);loss.backward();opt.step()
        if cfg['method']=='mas':
            subset=torch.utils.data.Subset(ds,[0,1]);method=MAS(MASConfig());ctx=mas_context(model,plan,source,stage,method,subset,torch.device('cuda:0'));method.on_stage_end(ctx);method.on_stage_start(ctx)
            z=model(batch.x);opt.zero_grad();(.5*masked_bce_with_logits(z,t,m)+method.extra_loss(model,None)).backward();opt.step()
            state=cpu_tree(method.state_dict());restored=MAS(MASConfig());restored.load_state_dict(state);restored.on_stage_start(ctx)
            assert torch.equal(restored.extra_loss(model,None),method.extra_loss(model,None))
            del method,restored,state,ctx
        rows.append({'id':cfg['id'],'shape':list(batch.x.shape),'status':'PASS','peak_vram_bytes':torch.cuda.max_memory_allocated()})
        del model,opt,batch,z,t,m,loss;torch.cuda.empty_cache()
    _write_json(SUITE/'evidence/gpu_preflight.json',{'status':'PASS','gpu':torch.cuda.get_device_name(),'records':rows})

if __name__=='__main__':
    import sys
    gpu() if len(sys.argv)>1 and sys.argv[1]=='gpu' else cpu()
