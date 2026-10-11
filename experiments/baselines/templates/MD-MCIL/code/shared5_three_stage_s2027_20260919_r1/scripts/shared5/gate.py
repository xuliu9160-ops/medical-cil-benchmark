"""Fail-closed predecessor validation; never marks an upstream task complete."""
import argparse
from common import *
GROUPS=[('mas_mechanism_20260919',['mas_'],DEPS[0]),('new_baselines_20260919',['additional_'],DEPS[1]),('unified_vs_separate_20260919',['uvs_'],DEPS[2])]
def verify_group(group,prefixes,closure=None,jobs=None,states=None):
 closure=read(ROOT/'independent_runs'/group/'batch_closure.json') if closure is None else closure
 jobs=[read(p) for p in (COORD/'jobs').glob('*.json')] if jobs is None else jobs
 states=read(COORD/'state.json')['jobs'] if states is None else states
 assert closure.get('status')=='CLOSED' and closure.get('pending_confirmation') is False and closure.get('unresolved_shared_issues') is False,'group not explicitly clean/closed'
 assert Path(closure.get('owner_report','')).is_file(),'missing closure report'
 ids={j['id'] for j in jobs if any(j['id'].startswith(p) for p in prefixes)}
 assert ids and ids<=set(closure.get('completed_job_ids',[])),'closure omits planned/appended members'
 assert all(states.get(i,{}).get('status')=='COMPLETED' for i in ids),'unfinished/failed/retry member'
 return sorted(ids)
def guard(require_markers=True):
 states=read(COORD/'state.json')['jobs']
 if require_markers:assert all(states.get(i,{}).get('status')=='COMPLETED' for i in DEPS),'explicit closure dependency remains open'
 result={g:verify_group(g,p) for g,p,d in GROUPS}
 # If the predecessor's audited public core changed, admission needs a new
 # reviewed snapshot; a generic 'closed' flag cannot silently bless stale code.
 for row in read(SUITE/'evidence/core_code_comparison.json'):
  if row['compare']=='mas-mechanism-20260919':
   assert sha(ROOT/'code'/row['compare']/row['path'])==row['reference_sha256'],'audited core changed after Shared5 preparation: '+row['path']
 return result
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--close-uvs',action='store_true');a=p.parse_args()
 if a.close_uvs:
  ids=verify_group(GROUPS[2][0],GROUPS[2][1]);write(SUITE/'queue/uvs_closeout_accepted.json',{'status':'COMPLETED','checked_job_ids':ids,'owner_closure_sha256':sha(ROOT/'independent_runs/unified_vs_separate_20260919/batch_closure.json')})
 else:write(SUITE/'queue/barrier_complete.json',{'status':'COMPLETED','groups':guard()})
