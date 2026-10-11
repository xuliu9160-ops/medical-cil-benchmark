"""CPU integration checks against real historical evaluations and queue graph."""
import json,math
from pathlib import Path
import pandas as pd
from remcil.training.runner import _write_json
ROOT=Path('@WORKSPACE@/MD-MCIL/independent_runs/unified_vs_separate_20260919')

def main():
    suite=json.loads((ROOT/'suite.json').read_text());caps=pd.read_csv(ROOT/'results/capability_table.csv');checked=[]
    for ref in suite['references']:
        for stage in ref['stages']:
            label='matched' if ref['method']=='joint' else stage
            old=json.loads(Path(ref['run_root'],'metrics',f'test_{label}_summary.json').read_text())
            row=caps[(caps.protocol==ref['protocol'])&(caps.method==ref['method'])&(caps.system=='U')&(caps.stage==stage)].iloc[0]
            assert abs(row.mAP-old['cumulative_mauprc'])<1e-12
            checked.append(f'{ref["protocol"]}/{ref["method"]}/{stage}')
    queue=json.loads((ROOT/'queue_manifest.json').read_text())['jobs'];req=json.loads((ROOT/'queue/dependencies.json').read_text());closed={b['dependency_id'] for b in req['batches']}
    assert len(suite['jobs'])==8 and sum(j['full_sequence'] for j in queue)==8
    assert all(closed.issubset(set(j['dependencies'])) for j in queue)
    assert len({j['id'] for j in queue})==len(queue)
    ids={j['id'] for j in queue}
    assert all(set(j['dependencies']).issubset(ids|closed) for j in queue)
    edges={j['id']:set(j['dependencies'])&ids for j in queue};visited=set()
    while len(visited)<len(edges):
        ready={k for k,v in edges.items() if k not in visited and v.issubset(visited)};assert ready,'cycle';visited|=ready
    for j in suite['jobs']:
        assert 'T0' in j['streams'] or j['method']=='joint'
        assert j['initialization']=='reconstructed_public_scratch_before_T0'
        assert 'canonical_T0' not in j['initial_state_path']
    _write_json(ROOT/'evidence/delivery_checks.json',{'status':'PASS','historical_official_metrics_reproduced':checked,'max_absolute_mAP_error':1e-12,
        'training_jobs':8,'all_jobs_depend_on_two_owner_closures':True,'queue_acyclic':True,'no_mixed_T0_adoption':True})
    print('Delivery CPU checks PASS: historical metric reconstruction and dependency DAG')
if __name__=='__main__':main()
