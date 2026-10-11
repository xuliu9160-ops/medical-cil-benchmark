"""Frozen disease-balanced endpoints, within-pool selections, paired cluster CI."""
from common import *
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,pandas as pd

def details_path(row,split,stage):
 root=M/'outputs/D-MAS' if row.get('sequence_reused') and split=='dev' else runroot(row['run_id'])
 return root/f'metrics/{split}_{stage}_per_class.json'
def strictmean(v):return float(np.mean(v)) if v and all(x is not None and np.isfinite(x) for x in v) else None
def endpoints(row,split):
 order=row['order'];blocks=ORDERS[order];flat=sum(blocks,[]);intro={NAMES[c]:STAGES[i] for i,b in enumerate(blocks) for c in b};stages={};long=[];lookup={}
 for st in STAGES:
  rows=read(details_path(row,split,st));n=[6,10,14,18][STAGES.index(st)]
  if row.get('sequence_reused') and split=='dev':
   # Historical metrics predate patient-count fields; derive from immutable saved predictions.
   pred=pd.read_parquet(M/f'outputs/D-MAS/predictions/dev_{st}.parquet')
   for x in rows:
    sub=pred[pred.source==x['source']];c=x['class_id'];mask=np.stack(sub.valid_masks)[:,c].astype(bool);target=np.stack(sub.targets)[:,c];patients=sub.patient_id.to_numpy()
    x.update(valid_samples=int(mask.sum()),valid_patients=len(set(patients[mask])),positive_patients=len(set(patients[mask&(target==1)])),negative_patients=len(set(patients[mask&(target==0)])),AUROC_undefined_reason=None if x['AUROC'] is not None else 'no_positive_or_no_negative')
  legal=[x for x in rows if x['source']==SOURCES[1] or NAMES.index(x['class_name']) in SHARED]
  assert len(legal)==n+sum(c in SHARED for c in flat[:n]),(row['run_id'],st)
  pdisease={k:{} for k in ['AP','AUROC']}
  for x in legal:
   assert x['class_name']==NAMES[flat[x['class_id']]],x
   lookup[st,x['source'],x['class_name']]=x
   long.append({**row,'split':split,**x,'old_id':NAMES.index(x['class_name']),'head_row':x['class_id'],'introduced_stage':intro[x['class_name']]})
  for name in [NAMES[i] for i in flat[:n]]:
   rs=[x for x in legal if x['class_name']==name]
   for k in pdisease:pdisease[k][name]=strictmean([x[k] for x in rs])
  per_source={s:{k:strictmean([x[k] for x in legal if x['source']==s]) for k in ['AP','AUROC']} for s in SOURCES}
  stages[st]={'mAP':strictmean(list(pdisease['AP'].values())),'macro_AUROC':strictmean(list(pdisease['AUROC'].values())),'source_balanced_AUROC':strictmean([per_source[s]['AUROC'] for s in SOURCES]),'per_disease':pdisease,'per_source':per_source,'new_mAP':strictmean([pdisease['AP'][NAMES[i]] for i in blocks[STAGES.index(st)]]),'CT_only_mAP':strictmean([lookup[st,SOURCES[1],NAMES[i]]['AP'] for i in flat[:n] if i not in SHARED])}
 retention=[];losses=[];missing=[]
 for c in sorted(SHARED):
  name=NAMES[c];tau=intro[name]
  for source in SOURCES:
   first=lookup[tau,source,name];last=lookup['T3',source,name]
   rec=dict(run_id=row['run_id'],order=order,seed=row['seed'],lambda_mas=row.get('lambda_mas'),split=split,disease=name,old_id=c,source=source,first_stage=tau,has_retention_window=tau!='T3')
   for k in ['AP','AUROC']:
    rec['first_'+k]=first[k];rec['final_'+k]=last[k];rec['delta_'+k]=last[k]-first[k] if tau!='T3' and first[k] is not None and last[k] is not None else None
   retention.append(rec)
   if c in {1,10}:
    if rec['delta_AUROC'] is None:missing.append(f'{name}/{source}: no valid tau/final AUROC')
    else:losses.append(-rec['delta_AUROC'])
 terms=[]
 for c in flat[:14]:
  name=NAMES[c];tau=STAGES.index(intro[name]);history=[stages[st]['per_disease']['AP'][name] for st in STAGES[tau:3]];final=stages['T3']['per_disease']['AP'][name]
  terms.append(dict(disease=name,old_id=c,first_stage=intro[name],historical_max_AP=max(history) if all(v is not None for v in history) else None,final_AP=final,forgetting=max(history)-final if all(v is not None for v in history) and final is not None else None))
 adjacent=[];contribution=[]
 for c in flat:
  name=NAMES[c];tau=intro[name];first=stages[tau]['per_disease']['AP'][name];last=stages['T3']['per_disease']['AP'][name]
  contribution.append(dict(run_id=row['run_id'],split=split,disease=name,old_id=c,first_stage=tau,first_AP=first,final_AP=last,delta_AP=last-first if tau!='T3' and first is not None and last is not None else None,first_contribution=first/18 if first is not None else None,retention_contribution=(last-first)/18 if first is not None and last is not None else None,CT_only=c not in SHARED))
 for a,b in zip(STAGES,STAGES[1:]):
  for (st,source,name),v in lookup.items():
   if st!=a:continue
   w=lookup[b,source,name]
   adjacent.append(dict(run_id=row['run_id'],split=split,source=source,disease=name,from_stage=a,to_stage=b,delta_AP=w['AP']-v['AP'] if v['AP'] is not None and w['AP'] is not None else None,delta_AUROC=w['AUROC']-v['AUROC'] if v['AUROC'] is not None and w['AUROC'] is not None else None))
 out={k:stages['T3'][k] for k in ['mAP','macro_AUROC','source_balanced_AUROC','CT_only_mAP']}
 out.update(run_id=row['run_id'],order=order,seed=row['seed'],lambda_mas=row.get('lambda_mas'),split=split,F=strictmean([x['forgetting'] for x in terms]),Fws=max(losses) if len(losses)==4 else None,Fmean=strictmean(losses) if len(losses)==4 else None,primary_missing=missing,stages=stages,forgetting_terms=terms)
 return out,long,retention,adjacent,contribution

def choose(candidates,key,maximize=True,bound=None):
 valid=[x for x in candidates if x[key] is not None]
 if bound is not None:
  metric,eps=bound;valid=[x for x in valid if not x['primary_missing'] and x[metric] is not None and x[metric]<=eps]
 if not valid:return {'status':'NO_FEASIBLE' if bound else 'NO_VALID_CANDIDATE','run_id':None,'reason':'No candidate has the required defined endpoints and constraint.'}
 v=sorted(valid,key=lambda x:((-x[key] if maximize else x[key]),x['Fws'] if x['Fws'] is not None else float('inf'),x['run_id']))[0]
 return {'status':'SELECTED','run_id':v['run_id'],'value':v[key],'Fws':v['Fws'],'Fmean':v['Fmean']}
def seal(group):
 verify_freeze();path=N/f'outputs/seals/{group}.json'
 if path.exists():seal_check(group);return
 rows=[x for x in matrix() if x['order']==group];assert len(rows)==(6 if group=='D' else 9)
 results=[];files={}
 for row in rows:
  if not row['sequence_reused']:assert (runroot(row['run_id'])/'dev_complete.json').exists()
  x,*_=endpoints(row,'dev');results.append(x)
  for st in STAGES:
   p=details_path(row,'dev',st)
   # Copy old immutable dev to N only; old test is never read.
   if not p.is_relative_to(N):
    dest=runroot(row['run_id'])/f'metrics/dev_{st}_per_class.json';dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes());p=dest
   files[str(p.relative_to(N))]=sha(p)
 selections=[]
 for seed in [2027,2028,2029]:
  cand=[x for x in results if x['seed']==seed]
  for key,mx in [('mAP',True),('macro_AUROC',True),('source_balanced_AUROC',True),('F',False)]:selections.append(dict(order=group,seed=seed,rule=key,epsilon_pp=None,**choose(cand,key,mx)))
  for metric in ['Fmean','Fws']:
   for eps in [2,1,3,5]:selections.append(dict(order=group,seed=seed,rule='mAP_constrained_'+metric,epsilon_pp=eps,**choose(cand,'mAP',bound=(metric,eps/100))))
 csvwrite(N/f'outputs/seals/{group}_selections.csv',selections)
 write(path,dict(utc=utc(),freeze_sha256=sha(N/'freeze.json'),order=group,all_seeds_complete=True,dev_files=files,results=results,selections=selections,internal_units='0..1; pp divided by 100; unrounded selection',test_not_used=True))
 path.with_suffix('.sha256').write_text(sha(path)+'  '+path.name+'\n')

def prediction(row,st):
 return pd.read_parquet(runroot(row['run_id'])/f'predictions/test_{st}.parquet')
def weighted_auc_setup(df,source,name,flat,patients):
 sub=df[df.source==source];col=flat.index(NAMES.index(name));y=np.stack(sub.targets)[:,col];mask=np.stack(sub.valid_masks)[:,col].astype(bool);scores=np.stack(sub.logits)[:,col]
 sub=sub.loc[mask];y=y[mask];scores=scores[mask];idx=np.argsort(scores,kind='stable');scores=scores[idx];y=y[idx]
 if len(y)==0:return lambda counts:np.full(len(counts),np.nan)
 pi=np.array([patients[x] for x in sub.patient_id])[idx];starts=np.r_[0,1+np.where(scores[1:]!=scores[:-1])[0]]
 def calc(counts):
  weights=counts[:,pi];pos=np.add.reduceat(weights*y,starts,axis=1);neg=np.add.reduceat(weights*(1-y),starts,axis=1)
  numerator=(pos*(np.cumsum(neg,axis=1)-neg*.5)).sum(1);den=pos.sum(1)*neg.sum(1)
  return np.divide(numerator,den,out=np.full(len(counts),np.nan),where=den>0)
 return calc
def bootstrap(group):
 seal_check(group);out=N/f'outputs/statistics/{group}.json'
 if out.exists():return
 rows=[x for x in matrix() if x['order']==group];results=[];start=time.monotonic()
 for seed in [2027,2028,2029]:
  a=next(x for x in rows if x['seed']==seed and x['lambda_mas']==1);b=next(x for x in rows if x['seed']==seed and x['lambda_mas']==.25)
  assert all((runroot(x['run_id'])/'test_complete.json').exists() for x in [a,b])
  flat=sum(ORDERS[group],[])
  for c in [1,10]:
   tau=STAGES[next(i for i,bl in enumerate(ORDERS[group]) if c in bl)];name=NAMES[c]
   frames=[prediction(x,st) for x,st in [(a,tau),(a,'T3'),(b,tau),(b,'T3')]]
   for source in SOURCES:
    base=frames[0][frames[0].source==source].sort_values('sample_id')
    for df in frames[1:]:
     cur=df[df.source==source].sort_values('sample_id');assert list(base.sample_id)==list(cur.sample_id) and list(base.patient_id)==list(cur.patient_id)
     col=flat.index(c);assert np.array_equal(np.stack(base.targets)[:,col],np.stack(cur.targets)[:,col]);assert np.array_equal(np.stack(base.valid_masks)[:,col],np.stack(cur.valid_masks)[:,col])
    ids=sorted(set(base.patient_id));patients={x:i for i,x in enumerate(ids)};n=len(ids)
    funcs=[weighted_auc_setup(df,source,name,flat,patients) for df in frames]
    rndseed=int(digest(['MIDL2027_cluster_v1',group,seed,name,source])[:16],16);rng=np.random.default_rng(rndseed);deltas=[]
    for offset in range(0,10000,100):
     draw=rng.integers(0,n,size=(100,n));counts=np.zeros((100,n),np.int32)
     for j in range(100):counts[j]=np.bincount(draw[j],minlength=n)
     v=[fn(counts) for fn in funcs]
     deltas.append(np.column_stack([v[3]-v[1],(v[3]-v[2])-(v[1]-v[0])]))
    ds=np.concatenate(deltas);point=[fn(np.ones((1,n),int))[0] for fn in funcs]
    for k,label,estimate_value in [(0,'final_AUROC_L025_minus_L1',point[3]-point[1]),(1,'retention_delta_L025_minus_L1',(point[3]-point[2])-(point[1]-point[0]))]:
     good=ds[:,k][np.isfinite(ds[:,k])];lo,hi=np.quantile(good,[.025,.975]) if len(good) else [None,None]
     results.append(dict(order=group,seed=seed,disease=name,source=source,first_stage=tau,comparison=label,estimate=float(estimate_value) if np.isfinite(estimate_value) else None,low95=float(lo) if lo is not None else None,high95=float(hi) if hi is not None else None,replicates=10000,valid_replicates=len(good),undefined_replicates=10000-len(good),patients=n,rng_seed=rndseed,interval='percentile patient-cluster; synchronized models and tau/T3; independent source cohorts'))
 write(out,dict(status='COMPLETE',utc=utc(),seconds=time.monotonic()-start,rows=results));csvwrite(out.with_suffix('.csv'),results)

def rebuild():
 allr=[];long=[];ret=[];adj=[];cont=[];consequences=[]
 for row in matrix()+[dict(run_id=x,order='D',seed=2027,lambda_mas=None,package='R') for x in ['D-B','D-BS']]:
  for split in ['dev','test']:
   if not all(details_path(row,split,s).exists() for s in STAGES):continue
   r,l,t,a,c=endpoints(row,split);allr.append(r);long+=l;ret+=t;adj+=a;cont+=c
 out=N/'outputs/summary';out.mkdir(exist_ok=True)
 write(out/'endpoints.json',allr)
 csvwrite(out/'endpoints.csv',[{k:v for k,v in x.items() if k not in ['stages','forgetting_terms','primary_missing']} for x in allr]);csvwrite(out/'disease_source_stage.csv',long);csvwrite(out/'shared5_retention.csv',ret);csvwrite(out/'adjacent_stage_changes.csv',adj);csvwrite(out/'class_contributions.csv',cont)
 csvwrite(out/'stages.csv',[dict(run_id=x['run_id'],order=x['order'],seed=x['seed'],lambda_mas=x['lambda_mas'],split=x['split'],stage=st,mAP=v['mAP'],macro_AUROC=v['macro_AUROC'],new_mAP=v['new_mAP'],CXR_mAP=v['per_source'][SOURCES[0]]['AP'],CT_mAP=v['per_source'][SOURCES[1]]['AP'],CT_only_mAP=v['CT_only_mAP']) for x in allr for st,v in x['stages'].items()])
 means=[]
 for order in ORDERS:
  for lam in ([1.,.25] if order=='D' else [1.,.5,.25]):
   for split in ['dev','test']:
    xs=[x for x in allr if x['order']==order and x['lambda_mas']==lam and x['split']==split]
    for metric in ['mAP','macro_AUROC','source_balanced_AUROC','F','Fmean','Fws','CT_only_mAP']:
     values=[x[metric] for x in xs if x[metric] is not None]
     means.append(dict(order=order,lambda_mas=lam,split=split,metric=metric,n_training_seeds=len(values),mean=float(np.mean(values)) if values else None,sample_SD=float(np.std(values,ddof=1)) if len(values)>1 else None,complete_three_seed=len(values)==3))
  sp=N/f'outputs/seals/{order}.json'
  if sp.exists():
   selected=read(sp)['selections']
   for se in selected:
    base=next(x for x in selected if x['seed']==se['seed'] and x['rule']=='mAP');test=next((x for x in allr if x['run_id']==se['run_id'] and x['split']=='test'),None);bt=next((x for x in allr if x['run_id']==base['run_id'] and x['split']=='test'),None)
    consequences.append({**se,'test_mAP':test['mAP'] if test else None,'test_Fws':test['Fws'] if test else None,'delta_test_mAP_vs_dev_mAP':test['mAP']-bt['mAP'] if test and bt else None,'delta_test_Fws_vs_dev_mAP':test['Fws']-bt['Fws'] if test and bt and test['Fws'] is not None and bt['Fws'] is not None else None,'test_Fws_gt_5pp':bool(test['Fws']>.05) if test and test['Fws'] is not None else None})
 csvwrite(out/'three_seed_summary.csv',means);csvwrite(out/'selection_test_consequences.csv',consequences)
 counts=[]
 for order in ORDERS:
  xs=[x for x in allr if x['order']==order and x['split']=='test' and x['lambda_mas'] is not None and x['Fws'] is not None]
  counts.append(dict(order=order,scope='all frozen main configurations',numerator=sum(x['Fws']>.05 for x in xs),denominator=len(xs),threshold_pp=5))
 for rule in sorted({x['rule'] for x in consequences}):
  for eps in sorted({str(x['epsilon_pp']) for x in consequences if x['rule']==rule}):
   xs=[x for x in consequences if x['rule']==rule and str(x['epsilon_pp'])==eps and x['test_Fws_gt_5pp'] is not None]
   counts.append(dict(order='all independent pools',scope=rule,epsilon_pp=eps,numerator=sum(x['test_Fws_gt_5pp'] for x in xs),denominator=len(xs),threshold_pp=5))
 csvwrite(out/'test_threshold_counts.csv',counts)
 if allr:figures(allr,ret,out)
 return allr
def figures(allr,ret,out):
 import subprocess
 script=N/'scripts/plot_results.py'
 assert sha(script)=='a4cb3587f9645f86f7b659afa491bb6fafb0d206b358ee2abb9787f99167b78e'
 env=os.environ.copy();env['MPLCONFIGDIR']=str(N/'outputs/plot_cache');env['CUDA_VISIBLE_DEVICES']=''
 subprocess.run([sys.executable,'-B',str(script),str(out)],input=json.dumps({'allr':allr,'ret':ret}),text=True,check=True,env=env)
if __name__=='__main__':
 if sys.argv[1]=='seal':seal(sys.argv[2])
 elif sys.argv[1]=='bootstrap':bootstrap(sys.argv[2])
 elif sys.argv[1]=='rebuild':rebuild()
 else:raise ValueError(sys.argv)
