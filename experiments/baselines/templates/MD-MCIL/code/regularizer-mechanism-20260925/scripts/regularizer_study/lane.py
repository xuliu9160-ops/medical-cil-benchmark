"""Registered batch lane. Bounded sequential decisions, shared scheduler owns GPU.
Two jobs retain inherited lane locks through a final barrier; no new GPU scheduler.
"""
import argparse,subprocess,traceback,fcntl,math,time
from common import *
from evaluate import measure,eligible

def child(script,args,log):
 fd=int(os.environ['COORD_GPU_LOCK_FD'])
 with (STUDY/'logs'/log).open('ab',buffering=0) as f:
  subprocess.run([str(PYTHON),'-u','-B',str(CODE/'scripts/regularizer_study'/script),*args],cwd=CODE,env=os.environ.copy(),stdout=f,stderr=subprocess.STDOUT,pass_fds=(fd,),check=True)

def budget_status(name,status):
 with (STUDY/'budget.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);d=read(STUDY/'budget.json')
  next(r for r in d['sequences'] if r['run_id']==name)['status']=status;write(STUDY/'budget.json',d)

def reserve_sequence(name,method,strength,variant):
 with (STUDY/'budget.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX);p=STUDY/'budget.json';d=read(p) if p.exists() else {'limit':10,'T0_rebuild_limit':1,'T0_rebuilds':0,'sequences':[]}
  old=next((r for r in d['sequences'] if r['run_id']==name),None)
  row=dict(run_id=name,method=method,strength=strength,variant=variant,status='REGISTERED')
  if old:assert all(old[k]==row[k] for k in ['run_id','method','strength','variant'])
  else:
   assert len(d['sequences'])<d['limit'];d['sequences'].append(row);write(p,d)
  event(kind='sequence_registered',**row)
 make_plan(name,method,strength,variant)
 try:
  budget_status(name,'RUNNING')
  if not (STUDY/'runs'/name/'verification.json').exists():child('run.py',['--name',name],name+'.log')
  assert read(STUDY/'runs'/name/'verification.json')['status']=='COMPLETED'
  budget_status(name,'COMPLETED')
 except Exception:
  budget_status(name,'FAILED');raise
 return STUDY/'runs'/name

def work(method):
 verify();assert os.environ.get('COORD_GPU_LOCK_FD');start=time.monotonic()
 baseline=measure(RUNS[method])[0];reference=read(STUDY/'evidence/mas_reference.json')['selected_dev_metrics']
 child('probe.py',['--method',method],method+'_probe.log')
 probe=read(STUDY/'evidence'/f'{method}_probe.json');candidates=probe['candidates'];assert len(candidates)<=2
 original=.1 if method=='si' else 1.;runs=[dict(run_id=RUNS[method].name,root=str(RUNS[method]),strength=original,variant='original',metrics=baseline,eligible=True,reused=True)]
 for i,c in enumerate(candidates,1):
  name=f'{method}_strength_{i}';rr=reserve_sequence(name,method,c,'original');metrics=measure(rr)[0]
  runs.append(dict(run_id=name,root=str(rr),strength=c,variant='original',metrics=metrics,eligible=eligible(metrics,baseline),reused=False))
 best=max((r for r in runs if r['eligible']),key=lambda x:x['metrics']['final_AP'])
 gap=reference['final_AP']-baseline['final_AP'];gain=best['metrics']['final_AP']-baseline['final_AP'];explained=gain/gap if gap>0 else None
 decisions=dict(status='STRENGTH_COMPLETE',method=method,baseline=baseline,MAS_reference=reference,runs=runs,best_strength=best,initial_dev_gap=gap,dev_gap_fraction_closed=explained,selection='max final dev mAP among candidates satisfying <=1 pp loss in macro AUROC, first-new AP and each-source old-shared final AUROC versus original; retain all rows',test_access=False)
 write(STUDY/'analysis'/f'{method}_strength_decision.json',decisions)
 # Diagnose first; only now may one mechanism sequence be registered.
 distribution=read(STUDY/'analysis/importance_distribution.json')
 e=next(x for x in distribution if x['method']=='ewc' and x['stage']=='T0' and x['module']=='backbone')
 m=next(x for x in distribution if x['method']=='mas' and x['stage']=='T0' and x['module']=='backbone')
 concentrated=e['effective_fraction']<.01 and e['effective_fraction']<m['effective_fraction']/10
 mechanism_reason='SI damping is almost entirely a scalar in existing paths; first test global strength. No independently justified second SI factor selected.'
 if method=='ewc':
  mechanism_reason='stop after strength: >=50% dev gap closed or no positive residual gap or concentration criterion absent'
  if gap>0 and (explained is None or explained<.5) and reference['final_AP']-best['metrics']['final_AP']>.005 and concentrated:
   mechanism_reason='residual dev gap >0.5 pp, strength closes <50%, T0 backbone effective support <1% and <one tenth of MAS; single mean-preserving square-root intervention, original multi anchors/estimator/strength unchanged'
   name='ewc_sqrt';rr=reserve_sequence(name,'ewc',best['strength'],'sqrt');metrics=measure(rr)[0]
   runs.append(dict(run_id=name,root=str(rr),strength=best['strength'],variant='sqrt',metrics=metrics,eligible=eligible(metrics,baseline),reused=False))
   # No further tuning even if the variant fails.
 decisions.update(status='COMPLETED',runs=runs,mechanism_reason=mechanism_reason,lane_wall_seconds=time.monotonic()-start)
 write(STUDY/'analysis'/f'{method}_decision.json',decisions)

def main(method):
 try:work(method)
 except Exception as e:
  write(STUDY/'analysis'/f'{method}_decision.json',dict(status='FAILED',method=method,error=repr(e),traceback=traceback.format_exc()));event(kind='lane_failed',method=method,error=repr(e))
 # This is a finite experiment dependency barrier, not background model monitoring.
 # Both pre-registered workers finish before releasing GPUs to the previous batch.
 while not all((STUDY/'analysis'/f'{m}_decision.json').exists() for m in ['ewc','si']):
  states=read(QUEUE/'state.json')['jobs']
  for other in ['ewc','si']:
   dest=STUDY/'analysis'/f'{other}_decision.json'
   if not dest.exists() and states.get('regularizer_20260925_'+other,{}).get('status') in ['FAILED','BLOCKED']:
    write(dest,dict(status='FAILED',method=other,error='shared scheduler records failed peer lane'))
  time.sleep(10)
 with (STUDY/'report.lock').open('a+') as f:
  fcntl.flock(f,fcntl.LOCK_EX)
  if not (STUDY/'analysis/completion.json').exists():
   results=[read(STUDY/'analysis'/f'{m}_decision.json') for m in ['ewc','si']]
   write(STUDY/'candidate_freeze.json',dict(status='FROZEN',decisions={r['method']:r for r in results},time=time.time(),further_search=False))
   try:child('report.py',[],'final_report.log')
   except Exception as e:
    write(STUDY/'analysis/completion.json',dict(status='FAILED',error=repr(e),traceback=traceback.format_exc()))
 result=read(STUDY/'analysis/completion.json');write(STUDY/'queue'/f'{method}_completion.json',result)
 if result['status']!='COMPLETED':raise RuntimeError('study has technical failures; original attempts retained; inspect completion and logs')
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--method',choices=['ewc','si'],required=True);main(a.parse_args().method)
