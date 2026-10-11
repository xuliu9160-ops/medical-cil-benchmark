"""New, paired, same-GPU inference measurements; never reconstruct history."""
import json,time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from separate import *
from remcil.training.runner import _write_json
ROOT=Path('@WORKSPACE@/MD-MCIL/independent_runs/unified_vs_separate_20260919')

def checked_load(model,path):
    state=torch.load(path,map_location='cpu',weights_only=False)
    expected=json.loads((ROOT/'evidence/u_export_hashes.json').read_text()).get(str(path))
    if expected and model_state_sha256(state)!=expected:raise ValueError('U export tensor hash drift')
    model.load_state_dict(state)

def measure(model,x):
    model.eval()
    with torch.inference_mode():
        for _ in range(10):model(x)
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();samples=[]
        resident=torch.cuda.memory_allocated()
        for _ in range(50):
            torch.cuda.synchronize();t=time.perf_counter();model(x);torch.cuda.synchronize();samples.append(time.perf_counter()-t)
    return {'latency_p50_ms':float(np.quantile(samples,.5)*1000),'latency_p95_ms':float(np.quantile(samples,.95)*1000),
        'throughput_cases_per_second':len(x)/float(np.mean(samples)),'peak_vram_bytes':torch.cuda.max_memory_allocated(),'resident_bytes':resident,
        'warmup':10,'repeats':50,'kind':'new_measured_profile','precision':'float32','cold_load_included':False}

def training_microprofile(plan,suite):
    """New timing of current-data AdamW only; not a historical/full-MAS total."""
    from remcil.regularization.estimate import accumulate_per_sample_gradients,abs_transform
    from remcil.methods.mas import squared_output_norm
    provider=plan.build_provider();stage=plan.spec.stage_names[-1]
    batches={s:collate_source_batch([source_dataset(provider,s,stage)[i] for i in range(plan.config.batch_size[s])]) for s in plan.spec.source_names}
    rows=[]
    for system,source in [('U','both'),('S-full','native_2d'),('S-full','native_3d')]:
        if system=='U':
            model=build_initial_model(plan.config.model_config,len(plan.spec.global_classes),2027,2027)
            path=ROOT/'evidence/exports'/f'U_four_vanilla_{stage}.pt'
        else:
            cfg=next(j for j in suite['jobs'] if j['protocol']=='four' and j['method']=='vanilla' and j['source']==source)
            model=make_model(plan,source,stage);path=Path(cfg['run_root'])/'checkpoints'/f'deploy_{stage}.pt'
        checked_load(model,path);model.cuda();model.train()
        opt=build_optimizer(model,plan.config.optimizer)
        selected={g:to_model(model,b) for g,b in batches.items() if source=='both' or source==g}
        def step():
            opt.zero_grad(set_to_none=True);loss=0
            for b in selected.values():
                z=model(b.x);t,m=prefix_slice_labels(b.target,b.valid_label_mask,z.shape[1]);loss=loss+.5*masked_bce_with_logits(z,t,m)
            loss.backward();opt.step()
        for _ in range(3):step()
        torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();elapsed=[]
        for _ in range(10):
            torch.cuda.synchronize();t=time.perf_counter();step();torch.cuda.synchronize();elapsed.append(time.perf_counter()-t)
        rows.append({'system':system,'source':source,'scope':'current_data_AdamW_step_only_no_MAS_penalty_or_IO','seconds_p50':float(np.median(elapsed)),
            'warmup':3,'repeats':10,'peak_vram_bytes':torch.cuda.max_memory_allocated(),'kind':'new_short_profile_not_historical_total'})
        for g,b in selected.items():
            probe=SimpleNamespace(x=b.x[:2]);torch.cuda.synchronize();t=time.perf_counter()
            result=accumulate_per_sample_gradients(model,[probe],scalar_fn=squared_output_norm,transform=abs_transform)
            torch.cuda.synchronize();seconds=time.perf_counter()-t
            rows.append({'system':system,'source':g,'scope':'MAS_importance_two_samples_no_extrapolation','seconds_p50':None,'seconds':seconds,
                'samples':result.num_samples,'forwards':result.num_forwards,'backwards':result.num_gradient_evaluations,'kind':'new_short_profile_not_historical_total'})
            del result,probe
        del model,opt,selected;torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(ROOT/'results/training_microprofiles.csv',index=False)


def main():
    gate(ROOT);verify_freeze(ROOT);suite=json.loads((ROOT/'suite.json').read_text());rows=[]
    plan=RunPlan.from_json(ROOT/'plans/four.json');configure_runtime(plan.config);stage=plan.spec.stage_names[-1]
    for method in ('vanilla','mas','joint'):
        for source in plan.spec.source_names:
            for system in ('U','S-full'):
                if system=='U':
                    model=build_initial_model(plan.config.model_config,len(plan.spec.global_classes),2027,2027)
                    path=ROOT/'evidence/exports'/f'U_four_{method}_{stage}.pt'
                else:
                    cfg=next(j for j in suite['jobs'] if j['protocol']=='four' and j['method']==method and j['source']==source)
                    assert json.loads(Path(cfg['run_root'],'status.json').read_text())['status']=='COMPLETED'
                    model=make_model(plan,source,stage);path=Path(cfg['run_root'])/'checkpoints'/f'deploy_{stage}.pt'
                checked_load(model,path);model.cuda()
                for batch in (1,4):
                    shape=(batch,1,224,224) if source=='native_2d' else (batch,1,112,112,112)
                    x=torch.zeros(shape,device='cuda');rows.append({'system':system,'method':method,'source':source,'batch':batch,'gpu':torch.cuda.get_device_name(),**measure(model,x)})
                    del x
                del model;torch.cuda.empty_cache()
    pd.DataFrame(rows).to_csv(ROOT/'results/inference_profiles.csv',index=False)
    # Update existing resource rows without adding profile rows to parameter sums.
    resource=pd.read_csv(ROOT/'system_resources.csv')
    for r in rows:
        mask=(resource.protocol=='four')&(resource.system==r['system'])&(resource.method==r['method'])&(resource.stage=='T3')
        if r['system']=='S-full':mask &= resource.source==r['source']
        for key in ('latency_p50_ms','latency_p95_ms','throughput_cases_per_second','peak_vram_bytes','resident_bytes'):
            resource.loc[mask,f'{r["source"]}_batch{r["batch"]}_{key}']=r[key]
        resource.loc[mask,'profile_gpu']=r['gpu'];resource.loc[mask,'profile_kind']='new_measured_profile'
    resource.to_csv(ROOT/'system_resources.csv',index=False)
    training_microprofile(plan,suite)
    _write_json(ROOT/'results/profile_completion.json',{'status':'COMPLETED','rows':len(rows),'gpu':torch.cuda.get_device_name(),
        'simultaneous_two_model_residency':'not_measured','single_source_on_demand':True,'no_cold_loading_or_mixture_latency':True})
if __name__=='__main__':main()
