"""Frozen CPU-only nine-stage summaries and three paired patient-cluster intervals."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import numpy as np,pandas as pd

def mean(x):return float(np.mean(x)) if len(x) and all(v is not None and np.isfinite(v) for v in x) else None

def tables(split):
 long=[];stages=[];ret=[];adj=[];ages=[];groups=[];ends=[]
 for run in RUNS:
  cells={};balanced={}
  for i,st in enumerate(STAGES):
   path=root(run)/f'metrics/{split}_{st}_per_class.json';details=read(path)
   assert len(details)==2*(2*i+2)
   for row in details:
    c=row['class_id'];src=row['source'];legal=src=='native_3d' or c in SHARED
    assert row['class_name']==NAMES[c]
    key=(st,src,c);assert key not in cells;cells[key]=row
    if legal:assert row['AP'] is not None and row['AUROC'] is not None
    long.append(dict(run_id=run,**row,legal=legal,introduced_stage=f'T{c//2}',parent_stage=f'T{PARENTS[c//2]}',age=i-c//2,CT_only_new_supervision=i in CT_ONLY))
   for c in range(2*i+2):balanced[i,c]=mean([cells[st,s,c]['AP'] for s in SOURCES if s=='native_3d' or c in SHARED])
   forgotten=[max(balanced[j,c] for j in range(c//2,i))-balanced[i,c] for c in range(2*i)]
   mAP=mean([balanced[i,c] for c in range(2*i+2)])
   summary=dict(run_id=run,split=split,stage=st,mAP=mAP,average_forgetting=mean(forgotten),new_class_mAP=mean([balanced[i,c] for c in [2*i,2*i+1]]),old_class_mAP=mean([balanced[i,c] for c in range(2*i)]),CT_only_new_supervision=i in CT_ONLY)
   stages.append(summary)
   if split=='dev':
    native=read(root(run)/f'metrics/dev_{st}_summary.json');assert abs(mAP-native['cumulative_mauprc'])<1e-12
    assert (summary['average_forgetting'] is None)==(native['average_forgetting'] is None)
    if summary['average_forgetting'] is not None:assert abs(summary['average_forgetting']-native['average_forgetting'])<1e-12
   for c in range(2*i+2):
    for src in SOURCES:
     if src=='native_2d' and c not in SHARED:continue
     here=cells[st,src,c];initial=cells[f'T{c//2}',src,c]
     ages.append(dict(run_id=run,split=split,stage=st,class_id=c,disease=NAMES[c],source=src,age=i-c//2,AP=here['AP'],AUROC=here['AUROC'],AP_change=here['AP']-initial['AP'],AUROC_change=here['AUROC']-initial['AUROC'],CT_only_new_supervision=i in CT_ONLY))
     if c<2*i:
      prev=cells[f'T{i-1}',src,c];adj.append(dict(run_id=run,split=split,stage=st,previous_stage=f'T{i-1}',class_id=c,disease=NAMES[c],source=src,AP_change=here['AP']-prev['AP'],AUROC_change=here['AUROC']-prev['AUROC'],CT_only_new_supervision=i in CT_ONLY))
  for c in range(18):
   for src in SOURCES:
    if src=='native_2d' and c not in SHARED:continue
    first=cells[f'T{c//2}',src,c];last=cells['T8',src,c]
    assert (first['positive'],first['negative'],first['valid_patients'])==(last['positive'],last['negative'],last['valid_patients'])
    ret.append(dict(run_id=run,split=split,class_id=c,disease=NAMES[c],source=src,tau=f'T{c//2}',group='shared5' if c in SHARED else 'CT_exclusive13',initial_AP=first['AP'],final_AP=last['AP'],AP_change=last['AP']-first['AP'],initial_AUROC=first['AUROC'],final_AUROC=last['AUROC'],AUROC_change=last['AUROC']-first['AUROC'],signed_AUROC_loss=first['AUROC']-last['AUROC'],positive=first['positive'],negative=first['negative'],patients=first['valid_patients']))
  losses=[cells[f'T{c//2}',s,c]['AUROC']-cells['T8',s,c]['AUROC'] for c in [1,10] for s in SOURCES]
  ends.append(dict(run_id=run,split=split,mAP=stages[-1]['mAP'],average_forgetting=stages[-1]['average_forgetting'],Fws_CM_PE_T8=max(losses),CM_CXR_loss=losses[0],CM_CT_loss=losses[1],PE_CXR_loss=losses[2],PE_CT_loss=losses[3]))
  for group,cs in [('shared5',sorted(SHARED)),('CT_exclusive13',[c for c in range(18) if c not in SHARED])]:
   group_rows=[x for x in ret if x['run_id']==run and x['class_id'] in cs]
   groups.append(dict(run_id=run,split=split,group=group,final_mAP=mean([balanced[8,c] for c in cs]),initial_mAP=mean([mean([x['initial_AP'] for x in group_rows if x['class_id']==c]) for c in cs]),mean_signed_AP_change=mean([mean([x['AP_change'] for x in group_rows if x['class_id']==c]) for c in cs])))
 return dict(disease_source_stage=long,stages=stages,first_final=ret,adjacent=adj,age_retention=ages,groups=groups,endpoints=ends)

def write_tables(split,destination):
 data=tables(split)
 for name,rows in data.items():csvwrite(destination/f'{split}_{name}.csv',rows);write(destination/f'{split}_{name}.json',rows)
 return data

def seal():
 verify_freeze();assert read(N/'evidence/preparation.json')['status']=='PASS'
 for r in RUNS:assert read(root(r)/'dev_complete.json')['stages']==STAGES
 data=write_tables('dev',N/'outputs/analysis');files={}
 for r in RUNS:
  for p in list((root(r)/'metrics').glob('dev*'))+list((root(r)/'evidence').glob('*complete.json'))+[root(r)/'dev_complete.json']:files[str(p.relative_to(N))]=sha(p)
 for p in [N/'analysis_plan.json',N/'run_matrix.frozen.csv',N/'evidence/preparation.json']:files[str(p.relative_to(N))]=sha(p)
 ends=data['endpoints'];selection=dict(best_ability=sorted(ends,key=lambda x:(-x['mAP'],x['run_id']))[0]['run_id'],best_retention=sorted(ends,key=lambda x:(x['Fws_CM_PE_T8'],x['run_id']))[0]['run_id'])
 # Verify each disease/source evaluation membership, targets and masks never change after introduction.
 audits=[]
 for r in RUNS:
  frames={st:pd.read_parquet(root(r)/f'predictions/dev_{st}.parquet') for st in STAGES}
  for c in range(18):
   for src in SOURCES:
    if src=='native_2d' and c not in SHARED:continue
    reference=None
    for i in range(c//2,9):
     df=frames[f'T{i}'];d=df[df.source==src].sort_values('sample_id');valid=np.stack(d.valid_masks)[:,c].astype(bool);d=d.loc[valid];target=np.stack(d.targets)[:,c]
     h=digest(list(zip(d.sample_id,d.patient_id,target.tolist())))
     if reference is None:reference=h
     else:assert h==reference
    audits.append(dict(run_id=r,class_id=c,source=src,case_target_mask_sha256=reference))
 csvwrite(N/'outputs/analysis/dev_membership_invariance.csv',audits)
 files['outputs/analysis/dev_membership_invariance.csv']=sha(N/'outputs/analysis/dev_membership_invariance.csv')
 path=N/'outputs/dev_seal.json';payload=dict(freeze_sha256=sha(N/'freeze.json'),files=files,selection=selection,comparisons=read(N/'analysis_plan.json')['comparisons'],status='ALL_SIX_DEV_SEALED',performance_gate=False)
 if path.exists():assert {k:v for k,v in read(path).items() if k!='utc'}==payload
 else:write(path,dict(utc=utc(),**payload));path.with_suffix('.sha256').write_text(sha(path)+'  dev_seal.json\n')
 print('DEV_SEALED',flush=True)

def weighted_setup(df,source,col,patients,metric):
 sub=df[df.source==source];y=np.stack(sub.targets)[:,col];mask=np.stack(sub.valid_masks)[:,col].astype(bool);scores=np.stack(sub.logits)[:,col];sub=sub.loc[mask];y=y[mask];scores=scores[mask]
 idx=np.argsort(scores if metric=='AUROC' else -scores,kind='stable');scores=scores[idx];y=y[idx];pi=np.array([patients[x] for x in sub.patient_id],dtype=int)[idx];starts=np.r_[0,1+np.where(scores[1:]!=scores[:-1])[0]]
 def calc(counts):
  if len(y)==0:return np.full(len(counts),np.nan)
  weights=counts[:,pi];pos=np.add.reduceat(weights*y,starts,axis=1);neg=np.add.reduceat(weights*(1-y),starts,axis=1);P=pos.sum(1);NN=neg.sum(1)
  if metric=='AUROC':num=(pos*(np.cumsum(neg,axis=1)-neg*.5)).sum(1);den=P*NN
  else:
   cum=np.cumsum(pos+neg,axis=1);num=(pos*np.divide(np.cumsum(pos,axis=1),cum,out=np.zeros_like(pos,dtype=float),where=cum>0)).sum(1);den=P
  # A resample without either class is explicitly invalid for all interval inputs.
  return np.divide(num,den,out=np.full(len(counts),np.nan),where=(P>0)&(NN>0))
 return calc

def bootstrap():
 seal_check();verify_freeze();start=time.monotonic()
 for r in RUNS:assert (root(r)/'test_complete.json').exists()
 selected=[RUNS[i] for i in [1,2,3,4]];frames={};hashes={};patients={};cells=[(c,s) for c in [1,10] for s in SOURCES]
 for r in selected:
  for st in ['T0','T5','T8']:
   p=root(r)/f'predictions/test_{st}.parquet';frames[r,st]=pd.read_parquet(p);hashes[str(p.relative_to(N))]=sha(p)
 for src in SOURCES:
  base=frames[selected[0],'T8'];base=base[base.source==src].sort_values('sample_id');patients[src]={v:i for i,v in enumerate(sorted(set(base.patient_id)))}
  for r in selected:
   for st in ['T0','T5','T8']:
    d=frames[r,st];d=d[d.source==src].sort_values('sample_id');assert list(d.sample_id)==list(base.sample_id) and list(d.patient_id)==list(base.patient_id)
    width=2*(STAGES.index(st)+1);assert np.array_equal(np.stack(d.targets),np.stack(base.targets)[:,:width]);assert np.array_equal(np.stack(d.valid_masks),np.stack(base.valid_masks)[:,:width])
 funcs={}
 for r in selected:
  for c in range(18):
   for src in SOURCES:
    if src=='native_2d' and c not in SHARED:continue
    funcs[r,'AP',src,c,'T8']=weighted_setup(frames[r,'T8'],src,c,patients[src],'AP')
  for c,src in cells:
   for st in [f'T{c//2}','T8']:funcs[r,'AUROC',src,c,st]=weighted_setup(frames[r,st],src,c,patients[src],'AUROC')
 plan_=read(N/'analysis_plan.json');rng=np.random.default_rng(plan_['bootstrap_seed']);arrays={r:[] for r in selected}
 def evaluate(counts):
  values={k:f(counts[k[2]]) for k,f in funcs.items()};out={}
  for r in selected:
   ap=np.stack([np.mean(np.stack([values[r,'AP',s,c,'T8'] for s in SOURCES if s=='native_3d' or c in SHARED]),axis=0) for c in range(18)]).mean(0)
   losses=np.stack([values[r,'AUROC',s,c,f'T{c//2}']-values[r,'AUROC',s,c,'T8'] for c,s in cells],axis=1)
   out[r]=np.column_stack([ap,-losses,np.max(losses,axis=1)])
  return out
 point=evaluate({s:np.ones((1,len(patients[s])),int) for s in SOURCES})
 for i in range(0,10000,50):
  counts={s:rng.multinomial(len(p),np.full(len(p),1/len(p)),size=50) for s,p in patients.items()}
  current=evaluate(counts)
  for r in selected:arrays[r].append(current[r])
  if i%500==0:write(N/'outputs/statistics_progress.json',dict(replicates_done=i+50,total=10000,seconds=time.monotonic()-start))
 arrays={r:np.concatenate(v) for r,v in arrays.items()};base=RUNS[2];rows=[];names=['endpoint_mAP_difference','CM_CXR_retention_difference','CM_CT_retention_difference','PE_CXR_retention_difference','PE_CT_retention_difference','Fws_CM_PE_T8_difference']
 for r in [RUNS[1],RUNS[3],RUNS[4]]:
  diff=arrays[r]-arrays[base];estimate=point[r]-point[base]
  for j,name in enumerate(names):
   good=diff[:,j][np.isfinite(diff[:,j])];lo,hi=np.quantile(good,[.025,.975]) if len(good) else (None,None)
   rows.append(dict(comparison=r+' minus '+base,metric=name,estimate=float(estimate[0,j]),lower95=float(lo) if lo is not None else None,upper95=float(hi) if hi is not None else None,replicates=10000,valid_replicates=len(good),invalid_replicates=10000-len(good),statistics_seed=plan_['bootstrap_seed'],CI='paired percentile patient clusters; source-specific resampling; same draw shared across all methods/stages; max recomputed in fixed four cells',training_seed_uncertainty=False))
 dest=N/'outputs/analysis';dest.mkdir(exist_ok=True);np.savez_compressed(dest/'paired_replicates.npz',**arrays);csvwrite(dest/'paired_intervals.csv',rows)
 write(dest/'bootstrap.json',dict(status='COMPLETE',utc=utc(),rows=rows,input_sha256=hashes,replicates_sha256=sha(dest/'paired_replicates.npz'),seconds=time.monotonic()-start,patients_by_source={s:len(p) for s,p in patients.items()}));write_tables('test',dest)
 print('BOOTSTRAP_COMPLETE',flush=True)

if __name__=='__main__':
 if sys.argv[1]=='seal':seal()
 elif sys.argv[1]=='bootstrap':bootstrap()
 elif sys.argv[1]=='tables':write_tables(sys.argv[2],N/'outputs/analysis')
 else:raise ValueError(sys.argv[1])
