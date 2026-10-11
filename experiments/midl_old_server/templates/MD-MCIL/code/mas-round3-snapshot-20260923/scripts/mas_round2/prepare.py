"""CPU preparation: bind frozen inputs, verify actual T0/T2, create study plans."""
import argparse,json,hashlib
from pathlib import Path
import torch
from remcil.training.runner import RunPlan,_write_json
from remcil.training.checkpoint import model_state_sha256

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--study',type=Path,required=True);a=ap.parse_args();a.study=a.study.resolve();root=a.study.parents[1];old=root/'independent_runs/mas_mechanism_20260919';base=json.loads((old/'configs/M0_plan.json').read_text());adopt=json.loads((old/'configs/t0_adoption.json').read_text());hashes=json.loads((a.study/'initialization/source_hashes.json').read_text()) if (a.study/'initialization/source_hashes.json').exists() else {}
    paths={'T0':Path(adopt['complete']),'T2':old/'runs/M0/checkpoints/complete_T2.pt'}
    for stage,p in paths.items():
        if stage in hashes:
            for key in ['checkpoint','method_state_file']:hashes[stage][key]=str((root/hashes[stage][key]).resolve())
            continue
        d=torch.load(p,map_location='cpu',weights_only=False,mmap=True);h=model_state_sha256(d['model_state_dict']);assert h==d['model_state_sha256'];assert d['consolidation_complete'];ref=d['method_state_ref'];statefile=p.parent/ref['path'];s=torch.load(statefile,map_location='cpu',weights_only=False,mmap=True)['method_state'];entries=s['consolidation']['entries']
        assert entries[-1]['anchor_model_state_sha256']==h
        if stage=='T0':assert h==adopt['model_state_sha256']
        hashes[stage]={'checkpoint':str(p),'model_state_sha256':h,'protocol_sha256':d['protocol_sha256'],'method_state_file':str(statefile),'method_state_file_sha256_recorded':ref['sha256'],'raw_stage_entries':[e['stage'] for e in entries],'rng_keys':list(d['rng_state']),'optimizer_present':bool(d['optimizer_state_dict']),'epoch':d['epoch'],'global_step':d['global_step'],'actual_model_hash_recomputed_CPU':True}
        del d,s,entries
    _write_json(a.study/'initialization/source_hashes.json',hashes)
    variants=['C0','C1','C2','C3','S-CXR','S-CT','S-Both']
    for v in variants:
        plan=json.loads(json.dumps(base));plan['run'].update(run_id=v,output_dir=str(a.study/'runs'),release_freeze=str(a.study/'configs'/(v+'_freeze.json')),device='cuda:0')
        _write_json(a.study/'configs'/(v+'.json'),plan)
    _write_json(a.study/'suite.json',{'study':str(a.study),'seed':2027,'variants':variants,'T0_complete':str(paths['T0']),'M0_T2_complete':str(paths['T2']),'M0_root':str(old/'runs/M0'),'source_design':{'shared_indices':[0,1,6,10],'N':256,'sampling_seed':20270922,'boundary':'T2','changed_parameters':'backbone.* only','scale':'raw M0 T2 backbone increment total'},'bootstrap':{'resamples':1000,'seed':20270923,'unit':'source-specific patient clusters'},'GPUs':{'core':0,'source':1},'optional_calibration_sequences_registered':0,'planned_training_sequences':4,'planned_single_stage_continuations':3})
    print(json.dumps(hashes,indent=2))
if __name__=='__main__':main()
