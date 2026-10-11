"""Development uses only dev_* metrics. Final test read requires candidate freeze."""
import csv,statistics
from common import *
INTRO={i:('T0' if i<6 else 'T1' if i<10 else 'T2' if i<14 else 'T3') for i in range(18)}
SHARED=[0,1,6,10,14]
def mean(xs):
 xs=[x for x in xs if x is not None];return sum(xs)/len(xs) if xs else None
def csvwrite(p,rows):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
def measure(root,split='dev'):
 assert split in ['dev','test']
 if split=='test':assert (STUDY/'candidate_freeze.json').exists(),'test access requires frozen candidates'
 stages=[];cells=[];classes=[];initial={};history={};ret=[]
 for st in ['T0','T1','T2','T3']:
  summary=read(Path(root)/'metrics'/f'{split}_{st}_summary.json');cs=read(Path(root)/'metrics'/f'{split}_{st}_per_class.json');cells.extend([dict(run_id=Path(root).name,**x,valid=x['positive']+x['negative'],positive_rate=x['positive']/(x['positive']+x['negative']) if x['positive']+x['negative'] else None,low_support=min(x['positive'],x['negative'])<20) for x in cs])
  by={}
  for cid in range(18):
   data=[x for x in cs if x['class_id']==cid]
   ap=mean([x['AP'] for x in data]);auc=mean([x['AUROC'] for x in data])
   if ap is None:continue
   row=dict(run_id=Path(root).name,split=split,stage=st,class_id=cid,disease=data[0]['class_name'],AP=ap,AUROC=auc,introduction_stage=INTRO[cid]);classes.append(row);by[cid]=row
   if INTRO[cid]==st:initial[cid]=row
  prior=[]
  for oldstage in ['T0','T1','T2'][:int(st[1:])]:prior.append(mean([v['AP']-initial[c]['AP'] for c,v in by.items() if INTRO[c]==oldstage]))
  stages.append(dict(run_id=Path(root).name,split=split,stage=st,final_AP=summary['cumulative_mauprc'],macro_AUROC=mean([v['AUROC'] for v in by.values()]),new_AP=summary['new_mauprc'],old_AP=summary['old_mauprc'],F=summary['average_forgetting'],BWT=mean(prior)))
 for cid in range(18):
  for source in ['native_2d','native_3d']:
   first=next((x for x in cells if x['stage']==INTRO[cid] and x['source']==source and x['class_id']==cid),None)
   end=next((x for x in cells if x['stage']=='T3' and x['source']==source and x['class_id']==cid),None)
   if not end or not end['valid']:continue
   for metric in ['AP','AUROC']:
    fv=first[metric] if first else None;ev=end[metric]
    ret.append(dict(run_id=Path(root).name,split=split,class_id=cid,disease=end['class_name'],source=source,shared=cid in SHARED,metric=metric,first_stage=INTRO[cid],first_value=fv,final_value=ev,change=ev-fv if INTRO[cid]!='T3' and fv is not None and ev is not None else None,observation='learning_only' if INTRO[cid]=='T3' else 'retention',positive=end['positive'],negative=end['negative'],positive_rate=end['positive_rate'],low_support=end['low_support']))
 result=dict(stages[-1]);result['first_new_AP']=mean([s['new_AP'] for s in stages[1:]])
 for source in ['native_2d','native_3d']:
  for metric in ['AP','AUROC']:
   q=[x for x in ret if x['source']==source and x['shared'] and x['first_stage']!='T3' and x['metric']==metric];result[source+'_'+metric+'_final']=mean([x['final_value'] for x in q]);result[source+'_'+metric+'_change']=mean([x['change'] for x in q])
 return result,stages,cells,classes,ret

def eligible(candidate,baseline):
 # Offline development guardrails, fixed before new dev/test outcomes.
 keys=['macro_AUROC','first_new_AP','native_2d_AUROC_final','native_3d_AUROC_final']
 return all(candidate[k] is not None and candidate[k]>=baseline[k]-.01 for k in keys)
