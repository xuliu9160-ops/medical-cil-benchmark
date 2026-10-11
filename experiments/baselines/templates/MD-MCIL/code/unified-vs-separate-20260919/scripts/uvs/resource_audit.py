"""CPU persistent-state accounting from real checkpoints, no historical GPU guesses."""
import json
from pathlib import Path
import pandas as pd
import torch
from separate import tensor_bytes,sha
from remcil.training.runner import _write_json
ROOT=Path('@WORKSPACE@/MD-MCIL/independent_runs/unified_vs_separate_20260919')

def main():
    torch.set_num_threads(1);suite=json.loads((ROOT/'suite.json').read_text());table=pd.read_csv(ROOT/'system_resources.csv');evidence=[]
    for ref in suite['references']:
        run=Path(ref['run_root'])
        for stage in ref['stages']:
            ck=run/'checkpoints'/('matched_resume.pt' if ref['method']=='joint' else f'complete_{stage}.pt')
            complete=ck.exists()
            if not complete:ck=run/'checkpoints'/f'resume_{stage}.pt'
            data=torch.load(ck,map_location='cpu',weights_only=False,mmap=True);mref=data.get('method_state_ref');mp=None
            state=data.get('method_state')
            if mref:
                mp=Path(mref['path']);mp=mp if mp.is_absolute() else ck.parent/mp
                state=torch.load(mp,map_location='cpu',weights_only=False,mmap=True)['method_state']
            opt=tensor_bytes(data.get('optimizer_state_dict'));mas=tensor_bytes(state) if ref['method']=='mas' else 0
            idx=(table.protocol==ref['protocol'])&(table.method==ref['method'])&(table.stage==stage)&(table.system=='U')
            for key,value in {'optimizer_payload_bytes':opt,'mas_payload_bytes':mas if complete or ref['method']!='mas' else None,'available_mas_payload_bytes':mas,'continuation_complete':complete,'snapshot_phase':'post_consolidation' if complete else 'historical_pre_consolidation_only','resume_file_bytes':ck.stat().st_size+(mp.stat().st_size if mp else 0),
                'algorithm_state_file_bytes':mp.stat().st_size if mp else 0,'archive_bytes_excluded':sum(p.stat().st_size for p in (run/'checkpoints').glob('*.pt'))}.items():table.loc[idx,key]=value
            evidence.append({'checkpoint':str(ck),'sha256':sha(ck),'method_state_file':str(mp) if mp else None,'method_state_sha256':sha(mp) if mp else None,
                'optimizer_payload_bytes':opt,'MAS_payload_bytes':mas,'continuation_complete':complete,'state_rule':'actual saved entries, not hypothetical compact omega+anchor','research_archive_excluded':True})
            table.to_csv(ROOT/'system_resources.csv',index=False);_write_json(ROOT/'evidence/persistent_state_audit.json',evidence)
            del data,state
    table.to_csv(ROOT/'system_resources.csv',index=False);_write_json(ROOT/'evidence/persistent_state_audit.json',evidence)
    assert not torch.cuda.is_initialized();print('CPU persistent state audit complete')
if __name__=='__main__':main()
