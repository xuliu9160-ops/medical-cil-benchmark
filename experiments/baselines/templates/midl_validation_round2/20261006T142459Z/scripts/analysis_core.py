from evaluate_a import *
from bootstrap_a import weighted as rank_weighted
import functools,time,collections
V=P.parent/'midl_validation/20261005T012001Z';M=P/'independent_runs/isbi_multiseed_20260928T034920Z'
SOURCES=['native_2d','native_3d'];CELLS=[(s,c) for c in [1,10] for s in SOURCES]
def weighted(u,weights,population):
 result=rank_weighted(u,weights,population)
 # Original formal compute_per_class_ap requires BOTH positive and negative support.
 # AUROC already marks exactly these same unsupported draws undefined.
 result[~np.isfinite(result[:,1]),0]=np.nan
 return result

def catalog(extended=False):
 assets=read(R/'asset_catalog.json')['assets']
 if extended:
  for origin in [V,R]:
   for j in read(origin/'configs/c_matrix.json'):
    seed=j.get('seed',2027);root=origin/'runs'/j['name'];a={'key':j['method']+'_'+('low' if '_low_' in j['name'] else 'high'),'seed':seed,'run_id':j['name'],'run_root':str(root),'completed':(root/'verification.json').exists(),'stages':[]}
    for stage in ['T0','T1','T2','T3']:
     pred={}
     for split in ['dev','test']:
      p=root/'predictions'/f'{split}_{stage}.parquet';q={'path':str(p),'exists':p.exists()}
      if p.exists():st=p.stat();q.update(bytes=st.st_size,mtime_ns=st.st_mtime_ns,stable=True)
      pred[split]=q
     a['stages'].append({'stage':stage,'predictions':pred})
    assets.append(a)
 return assets

def info(a,stage,split):return next(s for s in a['stages'] if s['stage']==stage)['predictions'][split]
@functools.lru_cache(maxsize=12)
def units_at(path):
 p=Path(path);s=p.stat();return load_prediction({'path':path,'exists':True,'stable':True,'bytes':s.st_size,'mtime_ns':s.st_mtime_ns})
def units(a,stage,split):return units_at(info(a,stage,split)['path'])
def paired(u,v):
 for k in ['ids','patients','y']:assert np.array_equal(u[k],v[k]),k

def point(a,split,exclude=()):
 stages=['Joint'] if a['key']=='joint' else ['T0','T1','T2','T3'];stagevals={};allunits={};details=[]
 for stage in stages:
  us=units(a,stage,split)
  if exclude:
   us={k:{field:value[~np.isin(u['ids'],exclude)] for field,value in u.items()} for k,u in us.items()}
  allunits[stage]=us;vals={}
  for k,u in us.items():
   m=metrics(u['y'],u['z']);vals[k]=m;details.append({'key':a['key'],'seed':a['seed'],'split':split,'stage':stage,'source':k[0],'class_id':k[1],**m})
  stagevals[stage]=vals
 final=stages[-1];mv=stagevals[final]
 def classmean(metric):
  by={c:[v[metric] for (s,cc),v in mv.items() if cc==c and v[metric] is not None] for c in sorted(set(c for s,c in mv))};return float(np.mean([np.mean(v) for v in by.values() if v]))
 row={'key':a['key'],'seed':a['seed'],'split':split,'run_id':a['run_id'],'mAP':classmean('AP'),'macro_AUROC':classmean('AUROC'),'source_balanced_AUROC':float(np.mean([np.mean([v['AUROC'] for (ss,c),v in mv.items() if ss==s and v['AUROC'] is not None]) for s in SOURCES])),'F_AP':None,'Fmean':None,'Fws':None,'status':'VALID'}
 if final=='T3':
  old=[]
  for c in range(14):
   history=[]
   for stage in stages:
    vv=[v['AP'] for (s,cc),v in stagevals[stage].items() if cc==c and v['AP'] is not None];history.append(float(np.mean(vv)) if vv else None)
   valid=[v for v in history[:-1] if v is not None]
   if valid and history[-1] is not None:old.append(max(valid)-history[-1])
  row['F_AP']=float(np.mean(old)) if len(old)==14 else None
  losses=[]
  for s,c in CELLS:
   u=allunits[TAU[c]].get((s,c));v=allunits['T3'].get((s,c));loss=None
   if u is not None and v is not None:
    paired(u,v);m0=stagevals[TAU[c]][s,c]['AUROC'];m3=mv[s,c]['AUROC'];loss=None if m0 is None or m3 is None else m0-m3
   row[f'loss_c{c}_{s}']=loss;losses.append(loss)
  if None not in losses:row.update(Fmean=float(np.mean(losses)),Fws=max(losses))
  else:row['status']='INDETERMINATE'
 if not exclude:
  f=Path(a['run_root'])/'metrics'/((('dev_step_027170_summary.json' if split=='dev' else 'test_matched_summary.json')) if final=='Joint' else f'{split}_T3_summary.json');old=read(f);assert abs(old['cumulative_mauprc']-row['mAP'])<1e-10,(a['key'],a['seed'],split,'mAP')
  if final=='T3' and old.get('average_forgetting') is not None:assert abs(old['average_forgetting']-row['F_AP'])<1e-10,(a['key'],row['F_AP'],old['average_forgetting'])
 return row,details

def choose(rows,criterion='max_mAP',epsilon=.02):
 if len(rows)==0 or any(r.get('Fws') is None or not np.isfinite(r['Fws']) or r.get('mAP') is None or not np.isfinite(r['mAP']) for r in rows):return {'status':'INDETERMINATE','key':None}
 candidates=rows
 if criterion=='constrained':
  candidates=[r for r in rows if r['Fws']<=epsilon]
  if not candidates:return {'status':'NO_FEASIBLE','key':None}
 objectives={'max_mAP':('mAP',-1),'constrained':('mAP',-1),'max_macro_AUROC':('macro_AUROC',-1),'max_source_balanced_AUROC':('source_balanced_AUROC',-1),'min_AP_F':('F_AP',1),'min_Fmean':('Fmean',1)};metric,sign=objectives[criterion]
 if any(r.get(metric) is None or not np.isfinite(r[metric]) for r in candidates):return {'status':'INDETERMINATE','key':None}
 best=min(sign*r[metric] for r in candidates);tied=[r for r in candidates if abs(sign*r[metric]-best)<=1e-12];fmin=min(r['Fws'] for r in tied);winner=min((r for r in tied if abs(r['Fws']-fmin)<=1e-12),key=lambda r:r['key']);return {'status':'SELECTED','key':winner['key'],'dev_mAP':winner['mAP'],'dev_Fws':winner['Fws'],'objective':metric,'objective_value':winner[metric]}

def selection(rows,pool):
 out=[]
 for seed in [2027,2028,2029]:
  dev=[x for x in rows if x['seed']==seed and x['split']=='dev' and x['key']!='joint'];assert len(dev)==pool
  for criterion,eps in [('max_mAP',.02)]+[('constrained',x) for x in [.01,.02,.03,.05]]+[(x,.02) for x in ['max_macro_AUROC','max_source_balanced_AUROC','min_AP_F','min_Fmean']]:
   q={'pool':pool,'seed':seed,'criterion':criterion,'epsilon':eps,**choose(dev,criterion,eps)};out.append(q)
 return out

def evaluate_selections(sel,rows):
 result=[]
 for q in sel:
  test=next((r for r in rows if r['seed']==q['seed'] and r['key']==q['key'] and r['split']=='test'),None);row=dict(q)
  if test:
   row.update({f'test_{k}':v for k,v in test.items() if k not in ['key','seed','split','run_id','status']});row['test_Fws_gt5pp']=test['Fws']>.05 if test['Fws'] is not None else None
   uncon=next(x for x in sel if x['pool']==q['pool'] and x['seed']==q['seed'] and x['criterion']=='max_mAP');base=next(x for x in rows if x['seed']==q['seed'] and x['key']==uncon['key'] and x['split']=='test');row['test_mAP_cost_vs_unconstrained']=base['mAP']-test['mAP'];row['test_mAP_relative_cost_vs_unconstrained']=(base['mAP']-test['mAP'])/base['mAP'] if base['mAP'] else None
  result.append(row)
 return result

def ci(arr):
 arr=np.asarray(arr);v=arr[np.isfinite(arr)];n=len(v);ok=n>=.9*len(arr);return {'CI95_low':float(np.quantile(v,.025)) if ok else None,'CI95_high':float(np.quantile(v,.975)) if ok else None,'valid_repeats':n,'undefined_repeats':len(arr)-n,'repeats':len(arr),'CI_status':'AVAILABLE' if ok else 'INSUFFICIENT_VALID_REPEATS'}
def populations(a,split):
 pops={}
 for stage in ['T0','T1','T2','T3']:
  df=pd.read_parquet(info(a,stage,split)['path'],columns=['source','patient_id'])
  for source,g in df.groupby('source'):
   pop=np.unique(g.patient_id.astype(str))
   if source in pops:assert np.array_equal(pops[source],pop), 'source cohort changes across stages'
   else:pops[source]=pop
 assert set(pops)==set(SOURCES)
 return pops

def rngseed(label):return int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],'little')
def bootweights(pops,seed,split,n=10000):return {s:np.random.default_rng(rngseed(f'271828:{seed}:{split}:{s}')).multinomial(len(p),np.full(len(p),1/len(p)),size=n).astype(np.float64) for s,p in pops.items()}
def score_draws(a,split,pops,weights,all_metrics=True):
 final=units(a,'T3',split);losses=[];cm=None
 for s,c in CELLS:
  u=units(a,TAU[c],split)[s,c];v=final[s,c];paired(u,v);first=weighted(u,weights[s],pops[s]);last=weighted(v,weights[s],pops[s]);loss=first[:,1]-last[:,1];losses.append(loss)
  if s=='native_2d' and c==1:cm=-loss
 result={'Fws':np.max(losses,axis=0),'Fmean':np.mean(losses,axis=0),'CM_CXR_delta':cm}
 if all_metrics:
  by=collections.defaultdict(list)
  for (s,c),u in final.items():
   if len(u['y']) and u['y'].sum():by[c].append(weighted(u,weights[s],pops[s])[:,0])
  assert len(by)==18
  result['mAP']=np.mean([np.mean(v,axis=0) for v in by.values()],axis=0)
 return result
