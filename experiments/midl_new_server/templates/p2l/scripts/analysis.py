from common import *
os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,pandas as pd,time
from remcil.protocol import ProtocolSpec

def mean(xs):return float(np.mean(xs)) if xs and all(x is not None and np.isfinite(x) for x in xs) else None

def endpoints(run,split):
 c=conf(run);pid=c['_new']['protocol'];spec=ProtocolSpec.from_json(c['protocol']);stages=list(spec.stage_names);intro={n:st.name for st in spec.stages for n in st.introduced_classes};legal={s:set(n for st in spec.stages for n in dict(st.supervised_classes_by_source)[s]) for s in SOURCES}
 base={'run_id':run,'protocol':pid,'method':c['method'],'seed':c['_new']['seed'],'split':split};long=[];summary=[];lookup={};disease={}
 for st in stages:
  raw=read(root(run)/f'metrics/{split}_{st}_per_class.json');rows=[x for x in raw if x['class_name'] in legal[x['source']]]
  for x in rows:lookup[st,x['source'],x['class_name']]=x;long.append({**base,**x,'split':split,'introduced_stage':intro[x['class_name']]})
  seen=spec.seen_class_names(st) if hasattr(spec,'seen_class_names') else [spec.global_classes[i] for i in spec.seen_class_indices(st)]
  disease[st]={metric:{n:mean([x[metric] for x in rows if x['class_name']==n]) for n in seen} for metric in ['AP','AUROC']}
  summary.append({**base,'stage':st,'mAP':mean(list(disease[st]['AP'].values())),'macro_AUROC':mean(list(disease[st]['AUROC'].values())),**{s+'_'+k:mean([x[k] for x in rows if x['source']==s]) for s in SOURCES for k in ['AP','AUROC']}})
 retention=[]
 for name in spec.global_classes:
  for source in SOURCES:
   if name not in legal[source]:continue
   first=lookup[intro[name],source,name];last=lookup[stages[-1],source,name];window=intro[name]!=stages[-1]
   retention.append({**base,'disease':name,'source':source,'first_stage':intro[name],'last_stage':stages[-1],'has_retention_window':window,**{f'{endpoint}_{k}':v for k in ['AP','AUROC'] for endpoint,v in [('first',first[k]),('final',last[k]),('delta',last[k]-first[k] if window and first[k] is not None and last[k] is not None else None)]}})
 old=[n for n in spec.global_classes if intro[n]!=stages[-1]];terms=[]
 for n in old:
  hist=[disease[s]['AP'][n] for s in stages[stages.index(intro[n]):-1]];last=disease[stages[-1]]['AP'][n]
  terms.append(max(hist)-last if all(v is not None for v in hist+[last]) else None)
 cells=[r for r in retention if r['disease'] in ['Cardiomegaly','Pleural Effusion']];losses=[-r['delta_AUROC'] if r['delta_AUROC'] is not None else None for r in cells]
 ws=max(losses) if len(losses)==4 and all(x is not None for x in losses) else None
 out={**summary[-1],'F':mean(terms),'F_old_class_count':len(old),'Fmean':mean(losses),'Fws':ws,'worst_cell':';'.join(r['disease']+'/'+r['source'] for r,v in zip(cells,losses) if v==ws) if ws is not None else None}
 return out,summary,long,retention

def seal(group):
 pid,seed=group.rsplit('_s',1);rows=[r for r in read(W/'matrix.json') if r['protocol']==pid and r['seed']==int(seed)];blocked=blocked_cells();files={};results=[];missing=[]
 for row in rows:
  run=row['run_id']
  if run in blocked:missing.append({'run_id':run,'reason':blocked[run]});continue
  assert (root(run)/'dev_complete.json').exists(),run
  out,*_=endpoints(run,'dev');results.append(out)
  for p in sorted((root(run)/'metrics').glob('dev*')):files[str(p)]=sha(p)
  files[str(root(run)/'dev_complete.json')]=sha(root(run)/'dev_complete.json')
 assert len(results)+len(missing)==6 # An all-technical-block group still gets an explicit empty seal.
 path=W/f'outputs/seals/{group}.json'
 obj={'group':group,'freeze_sha256':sha(W/'freeze.json'),'dev_files':files,'results':results,'technical_missing':missing,'no_performance_selection':True}
 if path.exists():assert {k:v for k,v in read(path).items() if k!='utc'}==obj
 else:write(path,{'utc':utc(),**obj})

def weighted_setup(df,source,col,patients,metric):
 sub=df[df.source==source];y=np.stack(sub.targets)[:,col];mask=np.stack(sub.valid_masks)[:,col].astype(bool);scores=np.stack(sub.logits)[:,col];sub=sub.loc[mask];y=y[mask];scores=scores[mask]
 idx=np.argsort(scores if metric=='AUROC' else -scores,kind='stable');scores=scores[idx];y=y[idx];pi=np.array([patients[x] for x in sub.patient_id],dtype=int)[idx]
 starts=np.r_[0,1+np.where(scores[1:]!=scores[:-1])[0]]
 def calc(counts):
  if len(y)==0:return np.full(len(counts),np.nan)
  weights=counts[:,pi];pos=np.add.reduceat(weights*y,starts,axis=1);neg=np.add.reduceat(weights*(1-y),starts,axis=1);P=pos.sum(1);N=neg.sum(1)
  if metric=='AUROC':num=(pos*(np.cumsum(neg,axis=1)-neg*.5)).sum(1);den=P*N
  else:num=(pos*np.divide(np.cumsum(pos,axis=1),np.cumsum(pos+neg,axis=1),out=np.zeros_like(pos,dtype=float),where=np.cumsum(pos+neg,axis=1)>0)).sum(1);den=P
  return np.divide(num,den,out=np.full(len(counts),np.nan),where=den>0)
 return calc

def bootstrap(group):
 pid,seed=group.rsplit('_s',1);seed=int(seed);out=W/f'outputs/statistics/{group}.json'
 if out.exists():return
 out.parent.mkdir(parents=True,exist_ok=True)
 spec=ProtocolSpec.from_json(MAINLINE/f'protocols/{pid}/protocol.json');final=spec.stage_names[-1];rows=[];arrays={};start=time.monotonic();blocked=blocked_cells()
 for method in ['P2L_CA']:
  b=f'{pid}_s{seed}_{method}'
  if b in blocked:continue
  for ref in METHODS[4:]:
   a=f'{pid}_s{seed}_{ref}'
   if a in blocked:continue
   assert all((root(r)/'test_complete.json').exists() for r in [a,b])
   for split in ['test','test_expert']:
    for name in ['Cardiomegaly','Pleural Effusion']:
     tau=next(st.name for st in spec.stages if name in st.introduced_classes);col=spec.global_classes.index(name)
     frames=[pd.read_parquet(root(r)/f'predictions/{split}_{st}.parquet') for r,st in [(a,tau),(a,final),(b,tau),(b,final)]]
     for source in SOURCES:
      if split=='test_expert' and source=='native_3d':continue # same CT cohort already reported
      base=frames[0][frames[0].source==source].sort_values('sample_id')
      for df in frames[1:]:
       cur=df[df.source==source].sort_values('sample_id');assert list(base.sample_id)==list(cur.sample_id) and list(base.patient_id)==list(cur.patient_id)
       assert np.array_equal(np.stack(base.targets)[:,col],np.stack(cur.targets)[:,col]) and np.array_equal(np.stack(base.valid_masks)[:,col],np.stack(cur.valid_masks)[:,col])
      patients={x:i for i,x in enumerate(sorted(set(base.patient_id)))};n=len(patients);rndseed=int(digest([pid,source,name,split])[:8],16)
      for metric in ['AP','AUROC']:
       funcs=[weighted_setup(df,source,col,patients,metric) for df in frames];rng=np.random.default_rng(rndseed);deltas=[]
       for i in range(0,10000,100):
        counts=rng.multinomial(n,np.full(n,1/n),size=min(100,10000-i));v=[f(counts) for f in funcs];deltas.append(np.column_stack([v[3]-v[1],(v[3]-v[2])-(v[1]-v[0])]))
       ds=np.concatenate(deltas);point=[f(np.ones((1,n),int))[0] for f in funcs]
       for k,label,value in [(0,'final',point[3]-point[1]),(1,'retention_delta',(point[3]-point[2])-(point[1]-point[0]))]:
        good=ds[:,k][np.isfinite(ds[:,k])];lo,hi=np.quantile(good,[.025,.975]) if len(good) else [None,None];key='|'.join([method,ref,split,name,source,metric,label]);arrays[key]=ds[:,k]
        rows.append({'protocol':pid,'seed':seed,'method':method,'reference':ref,'split':split,'disease':name,'source':source,'metric':metric,'endpoint':label,'estimate':float(value) if np.isfinite(value) else None,'low95':float(lo) if lo is not None else None,'high95':float(hi) if hi is not None else None,'replicates':10000,'valid_replicates':len(good),'undefined_replicates':10000-len(good),'patients':n,'rng_seed':rndseed,'interval':'descriptive percentile patient-cluster, paired within source and case; invalid resamples excluded without replacement','training_seed_uncertainty':False})
 np.savez_compressed(W/f'outputs/statistics/{group}_replicates.npz',**arrays);write(out,{'status':'COMPLETE','rows':rows,'seconds':time.monotonic()-start,'utc':utc()});csvwrite(out.with_suffix('.csv'),rows)

def rebuild(seeds,destination):
 dst=Path(destination);dst.mkdir(parents=True,exist_ok=True);ends=[];stages=[];long=[];ret=[];matrix=read(W/'matrix.json');completed=[];missing=[];blocks=blocked_cells()
 for row in matrix:
  if row['seed'] not in seeds:continue
  r=row['run_id']
  if not (root(r)/'test_complete.json').exists():missing.append({'run_id':r,'reason':blocks.get(r,'INCOMPLETE')});continue
  completed.append(r)
  for split in ['dev','test','test_expert']:
   x,s,l,t=endpoints(r,split);ends.append(x);stages+=s;long+=l;ret+=t
 for name,data in [('endpoints',ends),('stages',stages),('disease_source_stage',long),('retention',ret)]:write(dst/f'{name}.json',data);csvwrite(dst/f'{name}.csv',data)
 allstats=[]
 for f in list((MAINLINE/'outputs/statistics').glob('*.json'))+list((W/'outputs/statistics').glob('*.json')):
  d=read(f);allstats +=[x for x in d['rows'] if x['seed'] in seeds]
 csvwrite(dst/'paired_intervals.csv',allstats)
 summary=[]
 if len(seeds)==3:
  for pid in ['ordinary4','ordinary3','exposure4','shared5']:
   for method in METHODS:
    for split in ['dev','test','test_expert']:
     subset=[x for x in ends if x['protocol']==pid and x['method']==method and x['split']==split]
     if len(subset)!=3:continue
     for metric in ['mAP','macro_AUROC','F','Fmean','Fws']:
      vals=[x[metric] for x in subset];summary.append({'protocol':pid,'method':method,'split':split,'metric':metric,'n_seeds':3,'mean':float(np.mean(vals)) if all(v is not None for v in vals) else None,'sample_SD_ddof1':float(np.std(vals,ddof=1)) if all(v is not None for v in vals) else None})
  csvwrite(dst/'three_seed_summary.csv',summary)
 costs=[]
 for run in completed+ [x['run_id'] for x in read(W/'jobs.json') if x['seed'] in seeds and x['method'] in ['preadapt','matched_T0']]:
  p=root(run)/'costs.jsonl'
  if p.exists():
   for line in p.read_text().splitlines():costs.append({'run_id':run,**json.loads(line)})
 csvwrite(dst/'costs.csv',costs)
 csvwrite(dst/'historical_lifecycle_costs.csv',[x for x in read(W/'historical_lifecycle_costs.json') if x['seed'] in seeds])
 differences=[]
 for x in ends:
  if x['method'] not in METHODS[:4]:continue
  for ref in METHODS[4:]:
   found=[y for y in ends if y['protocol']==x['protocol'] and y['seed']==x['seed'] and y['split']==x['split'] and y['method']==ref]
   if not found:continue
   for k in ['mAP','macro_AUROC','F','Fmean','Fws']:
    a=x[k];b=found[0][k];differences.append({'protocol':x['protocol'],'seed':x['seed'],'split':x['split'],'method':x['method'],'reference':ref,'metric':k,'point_difference':a-b if a is not None and b is not None else None,'direction':'method minus reference; F/Fmean/Fws lower is better'})
 csvwrite(dst/'paired_point_differences.csv',differences)
 import subprocess
 env=dict(os.environ,CUDA_VISIBLE_DEVICES='',MPLCONFIGDIR=str(W/'outputs/plot_cache'),PYTHONDONTWRITEBYTECODE='1')
 subprocess.run([sys.executable,'-B',str(Path(__file__).parent/'visualize.py'),str(dst)],input=json.dumps({'ends':ends,'ret':ret,'seeds':seeds}),text=True,check=True,env=env)
 return {'completed':completed,'missing':missing,'ends':ends,'summary':summary}

if __name__=='__main__':
 if sys.argv[1]=='seal':seal(sys.argv[2])
 elif sys.argv[1]=='bootstrap':bootstrap(sys.argv[2])
 else:raise ValueError(sys.argv[1])
