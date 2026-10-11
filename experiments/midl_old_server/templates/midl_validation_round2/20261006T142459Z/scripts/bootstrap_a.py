from evaluate_a import *
# Fixed weighted rank estimators; grouping equal scores preserves ties exactly.
def weighted(u,weights,population):
 y=u['y'];z=u['z'];ids=np.searchsorted(population,u['patients']);order=np.argsort(-z,kind='stable');zz=z[order];yy=y[order];ii=ids[order];starts=np.r_[0,np.flatnonzero(zz[1:]!=zz[:-1])+1];values=[]
 for ww in np.array_split(weights,20):
  w=ww[:,ii];pos=np.add.reduceat(w*yy,starts,axis=1);neg=np.add.reduceat(w*(1-yy),starts,axis=1);tp=np.cumsum(pos,axis=1);nn=np.cumsum(neg,axis=1);Pp=tp[:,-1];Nn=nn[:,-1]
  with np.errstate(divide='ignore',invalid='ignore'):
   ap=np.sum(np.divide(tp,tp+nn,out=np.zeros_like(tp),where=tp+nn>0)*pos,axis=1)/Pp
   auc=np.sum(pos*(Nn[:,None]-nn+.5*neg),axis=1)/(Pp*Nn)
  values.append(np.c_[ap,auc])
 return np.concatenate(values)
def ci(v):
 v=np.asarray(v);good=np.isfinite(v);n=int(good.sum());lo,hi=np.quantile(v[good],[.025,.975]) if n>=900 else (None,None)
 return {'CI95_low':None if lo is None else float(lo),'CI95_high':None if hi is None else float(hi),'valid_repeats':n,'undefined_repeats':1000-n,'CI_status':'AVAILABLE' if n>=900 else 'INSUFFICIENT_VALID_REPEATS'}
def main():
 guard_writes();assets=read(R/'asset_catalog.json')['assets'];out=[];draws={};cache={};th=pd.read_csv(R/'outputs/A_thresholds.csv',float_precision='round_trip');op=pd.read_csv(R/'outputs/A_operating_points.csv');contrast_list=[]
 for a in assets:
  if a['key']=='joint':continue
  contrast_list.extend({'seed':a['seed'],'method':a['key'],'reference':'self_tau','unit':c+'_'+s} for c in ['Cardiomegaly','Pleural Effusion'] for s in ['native_2d','native_3d'])
  if a['key']!='vanilla':contrast_list.append({'seed':a['seed'],'method':a['key'],'reference':'mas' if a['key'].startswith('mas_lambda') else 'vanilla','unit':'four cells and Fws','tier':'primary only MAS low CXR Cardiomegaly retention; others exploratory'})
 write(R/'outputs/A_statistical_comparison_list.json',{'frozen_utc':utc(),'comparisons':contrast_list,'primary_count':6,'descriptive_uncorrected':True,'rng':314159,'repeats':1000,'CI_conditional_on':'trained models and frozen dev thresholds; no training or threshold-estimation uncertainty','old_six_bootstrap':'reference only; old contrast final_difference uses different original RNG; this script estimates retention change'})
 for a in assets:
  if a['key']=='joint':continue
  ident={k:a[k] for k in ['key','seed','run_id']};units={};population={};res={};losses=[];pointloss=[]
  for stage in ['T0','T2','T3']:
   info=next(s for s in a['stages'] if s['stage']==stage)['predictions']['test'];units[stage]=load_prediction(info)
   df=pd.read_parquet(info['path'])
   for source,g in df.groupby('source'):
    pop=np.unique(g.patient_id.astype(str));tag=(a['seed'],source)
    if tag not in draws:
     seed=int.from_bytes(hashlib.sha256(f'314159:{a["seed"]}:{source}'.encode()).digest()[:8],'little');weights=np.random.default_rng(seed).multinomial(len(pop),np.full(len(pop),1/len(pop)),size=1000).astype(float);draws[tag]=(pop,weights,seed)
    assert np.array_equal(draws[tag][0],pop);population[source]=pop
  for c in [1,10]:
   for source in ['native_2d','native_3d']:
    u=units[TAU[c]][source,c];v=units['T3'][source,c];assert np.array_equal(u['ids'],v['ids']) and np.array_equal(u['y'],v['y']) and np.array_equal(u['patients'],v['patients']);pop,w,seed=draws[a['seed'],source];first=weighted(u,w,pop);final=weighted(v,w,pop);delta=final-first;loss=-delta[:,1];losses.append(loss);point0=metrics(u['y'],u['z']);point3=metrics(v['y'],v['z']);pointloss.append(point0['AUROC']-point3['AUROC']);res[source,c]={'loss':loss,'first':first,'final':final,'point0':point0,'point3':point3,'u':u,'v':v};base={**ident,'source':source,'class_id':c,'class_name':CLASSES[c],'bootstrap_seed':seed,'repeats':1000,'tier':'descriptive own change'}
    for k,mi in [('AP',0),('AUROC',1)]:
     for label,arr,point in [('first',first[:,mi],point0[k]),('final',final[:,mi],point3[k]),('retention_change',delta[:,mi],point3[k]-point0[k])]:out.append({**base,'metric':k,'contrast':label,'estimate':point,**ci(arr)})
    for point in ['sensitivity90','youden']:
     q=th[(th.key==a['key'])&(th.seed==a['seed'])&(th.source==source)&(th.class_id==c)&(th.point==point)]
     if len(q)!=1 or pd.isna(q.iloc[0].threshold):continue
     t=float(q.iloc[0].threshold);ww=w[:,np.searchsorted(pop,u['patients'])];y=u['y'];denp=ww@y;denn=ww@(1-y)
     with np.errstate(divide='ignore',invalid='ignore'):
      se0=(ww@((u['p']>=t)*y))/denp;se3=(ww@((v['p']>=t)*y))/denp;sp0=(ww@((u['p']<t)*(1-y)))/denn;sp3=(ww@((v['p']<t)*(1-y)))/denn
     cf0=confusion(y,u['p'],t);cf3=confusion(y,v['p'],t)
     for metric,b0,b3 in [('sensitivity',se0,se3),('specificity',sp0,sp3)]:out.append({**base,'metric':metric,'contrast':'retention_change_'+point,'estimate':cf3[metric]-cf0[metric],'threshold':t,**ci(b3-b0)})
  fws=np.max(np.stack(losses),axis=0);out.append({**ident,'source':'independent_CXR_CT','class_name':'four required cells','metric':'Fws_AUROC','contrast':'own_signed_max_loss','estimate':max(pointloss),**ci(fws)});cache[a['seed'],a['key']]={'units':res,'fws':fws,'point_fws':max(pointloss)};print('bootstrap',a['key'],a['seed'],flush=True)
 for (seed,key),item in cache.items():
  if key=='vanilla':continue
  refkey='mas' if key.startswith('mas_lambda') else 'vanilla';ref=cache[seed,refkey]
  for (source,c),u in item['units'].items():
   v=ref['units'][source,c];assert np.array_equal(u['u']['ids'],v['u']['ids']) and np.array_equal(u['u']['y'],v['u']['y']);delta=v['loss']-u['loss'];point=(u['point3']['AUROC']-u['point0']['AUROC'])-(v['point3']['AUROC']-v['point0']['AUROC']);out.append({'key':key,'seed':seed,'reference':refkey,'source':source,'class_id':c,'class_name':CLASSES[c],'metric':'AUROC','contrast':'paired_difference_in_retention_change','estimate':point,'tier':'primary' if key.startswith('mas_lambda') and c==1 and source=='native_2d' else 'exploratory',**ci(delta)})
  out.append({'key':key,'seed':seed,'reference':refkey,'source':'independent_CXR_CT','class_name':'four required cells','metric':'Fws_AUROC','contrast':'paired_difference_Fws','estimate':item['point_fws']-ref['point_fws'],'tier':'exploratory',**ci(item['fws']-ref['fws'])})
 pd.DataFrame(out).to_csv(R/'outputs/A_paired_bootstrap.csv',index=False);write(R/'outputs/A_bootstrap_status.json',{'status':'COMPLETE','rows':len(out),'repeats_per_contrast':1000,'rngs':[{'seed':k[0],'source':k[1],'rng_seed':v[2],'patients':len(v[0])} for k,v in draws.items()],'utc':utc()})
if __name__=='__main__':main()
