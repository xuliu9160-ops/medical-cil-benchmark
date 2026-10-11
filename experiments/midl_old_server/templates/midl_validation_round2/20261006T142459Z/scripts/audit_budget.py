from analysis_core import *
import resource
FRACTIONS=[.1,.25,.5,.75,1.]
def subsets(pops,seed,split):
 weights={};drawrows=[]
 for source,pop in pops.items():
  rng=np.random.default_rng(rngseed(f'161803:{seed}:{split}:{source}'));ws=[];rep=0
  for fraction in FRACTIONS:
   n=max(1,int(np.floor(fraction*len(pop))));count=1 if fraction==1 else 500
   for k in range(count):
    ix=np.arange(len(pop)) if fraction==1 else np.sort(rng.choice(len(pop),n,replace=False));w=np.zeros(len(pop),dtype=float);w[ix]=1;ws.append(w);drawrows.append({'seed':seed,'split':split,'source':source,'fraction':fraction,'repeat':k,'draw_index':rep,'unique_patients':n,'available_patients':len(pop),'index_sha256':hashlib.sha256(ix.astype('<i8').tobytes()).hexdigest()});rep+=1
  weights[source]=np.stack(ws)
 return weights,drawrows

def supports(a,split,pops,weights):
 rows=[]
 candidate_cells=[cell for cell,u in units(a,'T3',split).items() if len(u['y'])] if split=='dev' else CELLS
 for s,c in candidate_cells:
  u=units(a,TAU[c],split)[s,c];w=weights[s][:,np.searchsorted(pops[s],u['patients'])];positive=w@u['y'];negative=w@(1-u['y'])
  for i,(p,n) in enumerate(zip(positive,negative)):rows.append({'seed':a['seed'],'split':split,'source':s,'class_id':c,'draw_index':i,'positive_records':int(p),'negative_records':int(n),'valid_AUROC':p>0 and n>0,'valid_formal_AP':p>0 and n>0,'support_role':'all legal mAP sources/classes' if split=='dev' else 'retention cells'})
 return rows

def main():
 start=time.monotonic();assets=[a for a in catalog() if a['key']!='joint'];lookup={(a['seed'],a['key']):a for a in assets};all_draws=[];allsupport=[];testrows=[];devrows=[];selectionrows=[];testpoints=read(R/'outputs/pool14_test_points.json');devpoints=read(R/'outputs/pool14_dev_points.json');fullselect=read(R/'outputs/pool14_selection_lock.json')['selections']
 # Check stable-score/tie weighted rank against the original estimators before budget evaluation.
 u={'y':np.array([1,0,1,0,1]),'z':np.array([.9,.7,.7,.1,.1]),'patients':np.array(['a','b','b','c','d'])};pop=np.array(['a','b','c','d']);w=np.array([[1,1,1,1],[2,0,1,3],[0,1,1,1]],float);got=weighted(u,w,pop)
 for k,ww in enumerate(w):
  iw=ww[np.searchsorted(pop,u['patients'])];assert abs(got[k,0]-average_precision_score(u['y'],u['z'],sample_weight=iw))<1e-12;assert abs(got[k,1]-roc_auc_score(u['y'],u['z'],sample_weight=iw))<1e-12
 unsupported=weighted(u,np.array([[1,0,0,0]],float),pop);assert not np.isfinite(unsupported).any()
 probe=lookup[2027,'mas'];pops=populations(probe,'dev');weights,draws=subsets(pops,2027,'dev');t=time.monotonic();score_draws(probe,'dev',pops,{s:w[:5] for s,w in weights.items()});write(R/'evidence/S_CPU_benchmark.json',{'status':'PASS','candidate_repetitions':5,'seconds':time.monotonic()-t,'maxrss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'threads':1,'no_nested_bootstrap':True,'ties_checked_against_sklearn':True})
 for seed in [2027,2028,2029]:
  ref=lookup[seed,'mas'];pops=populations(ref,'test');weights,draws=subsets(pops,seed,'test');all_draws.extend(draws);allsupport.extend(supports(ref,'test',pops,weights));deltas=[]
  for key in ['mas_lambda_0p25','mas']:
   a=lookup[seed,key];u=units(a,'T0','test')['native_2d',1];v=units(a,'T3','test')['native_2d',1];paired(u,v);deltas.append(weighted(v,weights['native_2d'],pops['native_2d'])[:,1]-weighted(u,weights['native_2d'],pops['native_2d'])[:,1])
  for d,value in zip([x for x in draws if x['source']=='native_2d'],deltas[0]-deltas[1]):testrows.append({**d,'retention_difference':float(value) if np.isfinite(value) else None,'valid':bool(np.isfinite(value))})
  pops=populations(ref,'dev');weights,draws=subsets(pops,seed,'dev');all_draws.extend(draws);allsupport.extend(supports(ref,'dev',pops,weights));matrix={}
  for a in [a for a in assets if a['seed']==seed]:
   matrix[a['key']]=score_draws(a,'dev',pops,weights);full=next(x for x in devpoints if x['seed']==seed and x['key']==a['key'])
   for metric in ['mAP','Fws','Fmean']:assert abs(matrix[a['key']][metric][-1]-full[metric])<1e-10,(a['key'],metric)
   for i in range(2001):devrows.append({'seed':seed,'key':a['key'],'draw_index':i,**{k:float(v[i]) if np.isfinite(v[i]) else None for k,v in matrix[a['key']].items()}})
  for d in [x for x in draws if x['source']=='native_2d']:
   i=d['draw_index'];rows=[{'key':key,**{metric:float(v[i]) for metric,v in values.items()}} for key,values in matrix.items()]
   for criterion in ['max_mAP','constrained']:
    chosen=choose(rows,criterion,.02);full=next(q for q in fullselect if q['seed']==seed and q['criterion']==criterion and q['epsilon']==.02);test=next((q for q in testpoints if q['seed']==seed and q['key']==chosen['key']),None)
    selectionrows.append({'seed':seed,'fraction':d['fraction'],'repeat':d['repeat'],'draw_index':i,'criterion':criterion,'epsilon':.02,**chosen,'same_as_full':chosen['key']==full['key'] and chosen['status']==full['status'],'fixed_full_test_mAP':test['mAP'] if test else None,'fixed_full_test_Fws':test['Fws'] if test else None,'test_reselection':False})
  print('S completed seed',seed,flush=True)
 pd.DataFrame(all_draws).to_csv(R/'outputs/S_draw_fingerprints.csv',index=False);pd.DataFrame(allsupport).to_csv(R/'outputs/S_support.csv',index=False);pd.DataFrame(testrows).to_csv(R/'outputs/S_test_MAS_subsamples.csv',index=False);pd.DataFrame(devrows).to_csv(R/'outputs/S_dev_candidate_aggregates.csv',index=False);pd.DataFrame(selectionrows).to_csv(R/'outputs/S_dev_selection_repeats.csv',index=False)
 dist=[]
 for (seed,fraction),g in pd.DataFrame(testrows).groupby(['seed','fraction']):
  good=g.retention_difference.dropna();dist.append({'seed':seed,'fraction':fraction,'repetitions':len(g),'valid':len(good),'invalid_fraction':1-len(good)/len(g),'median':good.median() if len(good) else None,'q025':good.quantile(.025) if len(good) else None,'q975':good.quantile(.975) if len(good) else None,'negative_sign_frequency':float((good<0).mean()) if len(good) else None,'interpretation':'finite-pool subsampling quantiles, not population CI or clinical power'})
 pd.DataFrame(dist).to_csv(R/'outputs/S_test_empirical_distribution.csv',index=False)
 df=pd.DataFrame(selectionrows);df.groupby(['seed','fraction','criterion','status','key'],dropna=False).size().rename('count').reset_index().to_csv(R/'outputs/S_selection_frequencies.csv',index=False);df.groupby(['seed','fraction','criterion']).agg(repeats=('same_as_full','size'),same_as_full_count=('same_as_full','sum'),same_as_full_frequency=('same_as_full','mean')).to_csv(R/'outputs/S_selection_stability.csv')
 write(R/'outputs/S_completion.json',{'status':'COMPLETE','utc':utc(),'seconds':time.monotonic()-start,'candidate_evaluations':len(devrows),'fractions':FRACTIONS,'repeats_per_partial_fraction':500,'full_sample_repeats':1,'sampled_without_replacement':True,'population_definition':'full source patient cohort including all-unknown-label records','AP_validity':'both positive and negative required in every legal class/source; missing yields INDETERMINATE','threads':1,'maxrss_KiB':resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,'full_sample_formal_CI':'pool14_paired_CI.csv MAS.25 primary; separate from subsampling','G1':'G1_pool14_completion.json and later G1_pool20_completion.json','no_power_claim':True})
if __name__=='__main__':main()
