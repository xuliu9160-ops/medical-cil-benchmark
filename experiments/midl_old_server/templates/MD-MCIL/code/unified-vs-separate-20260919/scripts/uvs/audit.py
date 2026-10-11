"""Validate historical reuse, budgets, prediction pairability and real state sizes."""
import json
from pathlib import Path
import pandas as pd
import torch
from separate import *
from remcil.training.runner import _write_json
ROOT=Path('@WORKSPACE@/MD-MCIL/independent_runs/unified_vs_separate_20260919')

def main():
    torch.set_num_threads(1);suite=json.loads((ROOT/'suite.json').read_text());budget=pd.read_csv(ROOT/'evidence/exposure_budget.csv');rows=[];capacities=[]
    for ref in suite['references']:
        plan=RunPlan.from_json(ROOT/'plans'/f'{ref["protocol"]}.json');run=Path(ref['run_root'])
        if ref['method']=='joint':
            cfg=json.loads((run/'resolved_config.json').read_text());status=json.loads((run/'status.json').read_text())
            rows.append({'reference':str(run),'matched_steps':cfg['matched_steps'],'matched_exposures':status['matched_source_exposures'],'decision':'reuse matched only; original supervision union; no test selection'})
            continue
        resolved=json.loads((run/'resolved_config.json').read_text())
        for field in ('model_config','base_data_order_seed','model_init_seed','head_init_seed','epochs_per_stage','batch_size','drop_last','optimizer','warmup_ratio','min_lr_ratio'):
            assert resolved['run'][field]==plan.config.to_dict()[field],(run,field)
        for stage in ref['stages']:
            report=json.loads((run/'reports'/f'stage_{stage}.json').read_text());expected=budget[(budget.protocol==ref['protocol'])&(budget.stage==stage)&(budget['mode']=='cil')]
            assert set(expected.updates)=={report['optimizer_steps']}
            details=report['epochs_detail'];observed={s:sum(e.get('per_source_sample_exposures',{}).get(s,0) for e in details) for s in plan.spec.source_names}
            full=len(details)==plan.config.epochs_per_stage and all('per_source_sample_exposures' in e for e in details)
            if full:
                for r in expected.itertuples():assert observed[r.source]==r.exposures,(run,stage,r.source)
            rows.append({'reference':str(run),'stage':stage,'updates':report['optimizer_steps'],'measured_exposures':observed if full else None,
                'exposure_basis':'historical_measured_plus_reconstructed_order' if full else 'frozen_sampler_reconstruction_only',
                'T0_hash':ref['T0_model_sha256'],'decision':'reuse with hardware/T0 and order-reconstruction limitations'})
    for protocol in ('four','three'):
        plan=RunPlan.from_json(ROOT/'plans'/f'{protocol}.json')
        for stage in plan.spec.stage_names:
            counts={}
            for source in plan.spec.source_names:
                model=make_model(plan,source,stage);counts[source]=sum(p.numel() for p in model.parameters());del model
            full=build_initial_model(plan.config.model_config,plan.spec.cumulative_head_size(stage),2027,2027)
            capacities.append({'protocol':protocol,'stage':stage,'U_parameters':sum(p.numel() for p in full.parameters()),'S_full_parameters':sum(counts.values()),
                **counts,'kind':'CPU_model_structure_count; not S trained accuracy evidence'})
            del full
    _write_json(ROOT/'evidence/reuse_validation.json',{'status':'PASS','references':rows})
    pd.DataFrame(capacities).to_csv(ROOT/'evidence/structural_capacities.csv',index=False)
    assert not torch.cuda.is_initialized();print('Reuse and exposure audit PASS')
if __name__=='__main__':main()
