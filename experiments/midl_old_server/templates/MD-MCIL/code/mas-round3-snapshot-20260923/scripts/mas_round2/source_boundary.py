"""Registered offline T2 boundary replay, never T3 historical-image access."""
import argparse,json,time,hashlib,os,resource
from pathlib import Path
import torch
from remcil.training.runner import RunPlan,_write_json
from remcil.training.checkpoint import load_checkpoint,model_state_sha256
from remcil.regularization.importance import ConsolidationState
from remcil.methods.mas_compact import CompactMAS
from remcil.data.labels import encode_evaluation_labels
from run import verify_release

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);a=p.parse_args();verify_release(a.study)
    complete=a.study/'evidence/source_boundary.json'
    if complete.exists() and json.loads(complete.read_text()).get('status')=='COMPLETED':return
    cfg=json.loads((a.study/'suite.json').read_text());plan=RunPlan.from_json(a.study/'configs/C0.json');__import__('remcil.training.runtime',fromlist=['configure_runtime']).configure_runtime(plan.config);provider=plan.build_provider();provider.assert_formal_ready();provider.preflight_quarantine()
    datasets=provider.train_datasets('T2');N=min(256,*[len(d) for d in datasets.values()]);N-=N%2
    if N<2:raise ValueError('insufficient independent samples')
    rng=torch.Generator(device='cpu').manual_seed(20270922)
    selected={s:torch.randperm(len(d),generator=rng)[:N].tolist() for s,d in datasets.items()}
    ids={s:[datasets[s].rows[i].sample_key for i in indices] for s,indices in selected.items()}
    _write_json(a.study/'initialization/source_sample_selection.json',{'seed':20270922,'N':N,'indices':selected,'sample_ids':ids,'Both':'first N/2 of each fixed source set','scope':'offline T2 boundary only'})
    source=load_checkpoint(cfg['M0_T2_complete'],plan.spec,expected_kind='resume',expected_stage='T2');expect=json.loads((a.study/'initialization/source_hashes.json').read_text())['T2']['model_state_sha256']
    if source.model_state_sha256!=expect or not source.consolidation_complete:raise ValueError('wrong T2')
    model=source.model.to('cuda:0').eval();cs=ConsolidationState();cs.load_state_dict(source.method_state['consolidation']);assert cs.stages==('T0','T1','T2')
    shared=[0,1,6,10];B=[(n,p) for n,p in model.named_parameters() if n.startswith('backbone.')];raw_last=cs.entry('T2').importance.values
    mass=sum(float(raw_last[n].double().sum()) for n,_ in B)
    if mass<=0:raise ValueError('original T2 backbone increment has zero mass')
    results={};support={};torch.cuda.reset_peak_memory_stats();torch.cuda.synchronize();started=time.monotonic()
    # Cache each source's sums so interruption after a source doesn't repeat that source.
    for s,indices in selected.items():
        cache=a.study/'initialization'/(s+'_boundary_gradient_cache.pt')
        if cache.exists():
            d=torch.load(cache,map_location='cpu',weights_only=False);assert d['sample_ids']==ids[s] and d['model_hash']==expect;results[s]=d['values'];support[s]=d['support'];continue
        full={n:torch.zeros_like(p) for n,p in B};half={n:torch.zeros_like(p) for n,p in B};patients=[];ys=[];ms=[];t=time.monotonic()
        for j,i in enumerate(indices):
            item=datasets[s][i];x=item['x'][None].to('cuda:0');q=model(x)[:,shared].square().sum();grads=torch.autograd.grad(q,[p for _,p in B],allow_unused=False)
            for (n,_),g in zip(B,grads):
                full[n]+=g.detach().abs()
                if j<N//2:half[n]+=g.detach().abs()
            row=datasets[s].rows[i];encoded=encode_evaluation_labels(plan.spec,'T2',s,row.observations);ys.append(encoded.target[shared]);ms.append(encoded.valid_label_mask[shared]);patients.append(row.patient_id)
        torch.cuda.synchronize();elapsed=time.monotonic()-t;y=torch.stack(ys);m=torch.stack(ms)
        def sup(k):return {'samples':k,'patients':len(set(patients[:k])),'positive':((y[:k]==1)&m[:k]).sum(0).tolist(),'negative':((y[:k]==0)&m[:k]).sum(0).tolist(),'valid':m[:k].sum(0).tolist()}
        support[s]={'full':sup(N),'half':sup(N//2),'actual_gradient_seconds':elapsed,'output_indices':shared,'source_normalization':'per sample absolute gradient mean'}
        results[s]={'full':{n:(v/N).cpu() for n,v in full.items()},'half':{n:(v/(N//2)).cpu() for n,v in half.items()}}
        tmp=cache.with_suffix('.partial');torch.save({'values':results[s],'support':support[s],'sample_ids':ids[s],'model_hash':expect},tmp);os.replace(tmp,cache)
        del full,half,grads
    original=cs.accumulated_entry('T3').importance.values;previous=ConsolidationState(cs.entries[:2]).accumulated_entry('T2').importance.values;stats=[]
    for variant,key in [('S-CXR','native_2d'),('S-CT','native_3d'),('S-Both',None)]:
        G=results[key]['full'] if key else {n:.5*results['native_2d']['half'][n]+.5*results['native_3d']['half'][n] for n,_ in B}
        denom=sum(float(v.double().sum()) for v in G.values())
        if denom<=0:raise ValueError('zero source gradient mass '+variant)
        m=CompactMAS(variant);m.migrate(source.method_state)
        for n,_ in B:m.A[n]=previous[n]+G[n]*(mass/denom)
        for n in original:
            if not n.startswith('backbone.') and not torch.equal(m.A[n],original[n]):raise ValueError('non-backbone state changed')
        path=a.study/'initialization'/(variant+'.pt');tmp=path.with_suffix('.partial');torch.save(m.state_dict(),tmp);os.replace(tmp,path)
        normalized=sum(float((G[n]*(mass/denom)).double().sum()) for n,_ in B)
        if abs(normalized-mass)>max(1e-10,2e-7*mass):raise ValueError('mass mismatch')
        stats.append({'variant':variant,'raw_mass':denom,'target_mass':mass,'normalized_mass':normalized,'scale':mass/denom,'samples':N,'model_state_sha256':expect,'state_file':str(path),'state_sha256':hashlib.sha256(path.read_bytes()).hexdigest()})
    provider.assert_quarantine_within_budget();torch.cuda.synchronize()
    _write_json(complete,{'status':'COMPLETED','GPU':torch.cuda.get_device_name(0),'scope':'offline replay of T2 boundary only','branches':stats,'support':support,'unique_gradient_evaluations':2*N,'total_gradient_seconds_including_cached_sources':sum(x['actual_gradient_seconds'] for x in support.values()),'effective_samples_per_branch':N,'shared_outputs':shared,'wall_seconds_this_attempt':time.monotonic()-started,'GPU_peak_allocated_bytes':torch.cuda.max_memory_allocated(),'CPU_peak_RSS_bytes':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss*1024,'common_rng_from':'M0 complete_T2 runtime restored independently by each branch'})
if __name__=='__main__':main()
