"""Owner-triggered admission of ONE explicit predecessor closeout, no scheduler."""
import argparse,json
from pathlib import Path
from remcil.training.runner import _write_json
from separate import sha
ROOT=Path('@WORKSPACE@/MD-MCIL/independent_runs/unified_vs_separate_20260919')

def main(batch):
    req=json.loads((ROOT/'queue/dependencies.json').read_text());item=next(r for r in req['batches'] if r['id']==batch)
    path=Path(item['closure_file']);closed=json.loads(path.read_text())
    if closed.get('status')!='CLOSED' or closed.get('pending_confirmation',True) or closed.get('unresolved_shared_issues',True):raise RuntimeError('owner closeout not clean')
    if not closed.get('owner_report') or not Path(closed['owner_report']).is_file():raise RuntimeError('missing formal owner report')
    jobs=[json.loads(p.read_text()) for p in Path(req['jobs_dir']).glob('*.json')]
    ids={j['id'] for j in jobs if any(j['id'].startswith(x) for x in item['job_prefixes'])}
    state=json.loads(Path(req['scheduler_state']).read_text())['jobs']
    if not ids.issubset(set(closed.get('completed_job_ids',[]))):raise RuntimeError('closure omitted appended job')
    if any(state.get(i,{}).get('status')!='COMPLETED' for i in ids):raise RuntimeError('incomplete/failed predecessor')
    _write_json(ROOT/'evidence'/f'{batch}_closeout_accepted.json',{'status':'COMPLETED','owner_closure':str(path),'sha256':sha(path),'checked_job_ids':sorted(ids)})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--batch',required=True);a=p.parse_args();main(a.batch)
