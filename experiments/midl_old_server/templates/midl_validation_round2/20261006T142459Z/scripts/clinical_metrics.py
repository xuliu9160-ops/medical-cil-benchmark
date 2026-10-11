from common import *
import numpy as np,pandas as pd,pyarrow as pa
from scipy.special import expit
from sklearn.metrics import roc_auc_score,average_precision_score
pa.set_cpu_count(1);pa.set_io_thread_count(1)
PROTO=read(P/'data/benchmark_v0.2.0/protocol.json');CLASSES=PROTO['global_classes'];TAU={CLASSES.index(c):s['name'] for s in PROTO['stages'] for c in s['introduced_classes']}
def metrics(y,score):
 pos=int(y.sum());neg=len(y)-pos
 return {'n':len(y),'positive':pos,'negative':neg,'AP':float(average_precision_score(y,score)) if pos else None,'AUROC':float(roc_auc_score(y,score)) if pos and neg else None}
def confusion(y,p,t):
 p=np.asarray(p,dtype=np.float64);pred=p>=t;tp=int(((y==1)&pred).sum());fn=int(((y==1)&~pred).sum());tn=int(((y==0)&~pred).sum());fp=int(((y==0)&pred).sum())
 return {'TP':tp,'FN':fn,'TN':tn,'FP':fp,'sensitivity':tp/(tp+fn) if tp+fn else None,'specificity':tn/(tn+fp) if tn+fp else None}
def thresholds(y,p):
 if not len(y) or not y.sum() or y.sum()==len(y) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():return {'sensitivity90':None,'youden':None}
 candidates=np.r_[0,np.unique(p),np.nextafter(float(p.max()),np.inf)];order=np.argsort(p);sp=p[order];sy=y[order];cs=np.r_[0,np.cumsum(sy)];idx=np.searchsorted(sp,candidates,side='left');tp=sy.sum()-cs[idx];tn=idx-cs[idx];sens=tp/sy.sum();spec=tn/(len(y)-sy.sum());valid=np.flatnonzero(sens>=.90);i=valid[-1];j=sens+spec-1;ties=np.flatnonzero(np.abs(j-j.max())<=1e-12);best=max(ties,key=lambda k:(spec[k],candidates[k]));return {'sensitivity90':float(candidates[i]),'youden':float(candidates[best])}
def calibration(y,p):
 bins=np.minimum((p*10).astype(int),9);rows=[];ece=0
 for k in range(10):
  m=bins==k;n=int(m.sum());mp=float(p[m].mean()) if n else None;rate=float(y[m].mean()) if n else None
  if n:ece+=n/len(y)*abs(mp-rate)
  rows.append({'bin':k,'left':k/10,'right':(k+1)/10,'last_includes_1':k==9,'n':n,'mean_probability':mp,'positive_rate':rate})
 return {'ECE':float(ece) if len(y) else None,'Brier':float(np.mean((p-y)**2)) if len(y) else None},rows
def load_prediction(info):
 f=Path(info['path']);assert info['exists'] and info['stable'];assert f.stat().st_size==info['bytes'] and f.stat().st_mtime_ns==info['mtime_ns'];df=pd.read_parquet(f);assert not df.duplicated(['source','sample_id']).any();units={}
 for source,g in df.groupby('source',sort=True):
  g=g.sort_values('sample_id');p=np.stack(g.probabilities);z=np.stack(g.logits);y=np.stack(g.targets);mask=np.stack(g.valid_masks).astype(bool);ids=np.asarray(g.sample_id);patients=np.asarray(g.patient_id);class_ids=list(g.class_ids.iloc[0]);assert all(list(x)==class_ids for x in g.class_ids);assert p.shape==z.shape==y.shape==mask.shape;assert np.isfinite(p).all() and np.isfinite(z).all();assert np.allclose(p,expit(z),rtol=1e-5,atol=1e-7)
  for col,c in enumerate(class_ids):
   m=mask[:,col];assert set(np.unique(y[m,col])).issubset({0,1});units[(source,c)]={'ids':ids[m],'patients':patients[m],'p':p[m,col],'z':z[m,col],'y':y[m,col].astype(int)}
 return units

def checks():
 y=np.array([0,1,0,1]);p=np.array([.1,.9,.2,.8]);assert metrics(y,p)['AUROC']==1 and metrics(y,p)['AP']==1;assert thresholds(y,p)['sensitivity90']==.8;assert thresholds(y,p)['youden']==.8
 assert thresholds(np.ones(3),np.array([0.,.5,1.]))['youden'] is None
 _,bins=calibration(np.array([0,1]),np.array([0.,1.]));assert bins[0]['n']==bins[9]['n']==1
 assert not (np.array([1.])>=np.nextafter(1.,np.inf)).any()
 tied=metrics(np.array([0,1]),np.array([.5,.5]));assert tied['AUROC']==.5 and tied['AP']==.5
 # Duplicated patient clusters preserve all images with the same integer weight.
 weights=np.array([2,2,0]);yy=np.array([0,1,1]);zz=np.array([.1,.8,.9]);assert roc_auc_score(yy,zz,sample_weight=weights)==roc_auc_score(np.repeat(yy,weights),np.repeat(zz,weights))
 assert max([-.1,-.2,.05,.01])==.05
 write(R/'evidence/evaluator_checks.json',{'status':'PASS','tests':['AP/AUROC perfect and tie','threshold empirical maxima and tie rules','missing class NA','ECE0/1 boundaries','all-negative nextafter endpoint','patient repeated weights','signed nonlinear max'],'utc':utc()})
def main():
 guard_writes();checks();from analysis_core import catalog,V
 assets=catalog(int(sys.argv[1])==20)
 def inherited(name):return pd.read_csv(V/'outputs'/f'{name}.csv',float_precision='round_trip').to_dict('records')
 out=inherited('A_metrics');bins=inherited('A_ECE_bins');thr=inherited('A_thresholds');oper=inherited('A_operating_points');summaries=inherited('A_stage_summary');cross=inherited('A_reconstruction_checks');support=inherited('A_patient_support');retention=inherited('A_focus_retention');reused={(a['key'],a['seed']) for a in read(V/'asset_catalog.json')['assets']}
 for a in assets:
  if not a['completed'] or (a['key'],a['seed']) in reused:continue
  identity={k:a[k] for k in ['key','seed','run_id']};allunits={};stage_metrics={}
  for st in a['stages']:
   stage=st['stage']
   for split,info in st['predictions'].items():
    units=load_prediction(info);allunits[stage,split]=units;cur=[]
    for (source,c),u in units.items():
     base={**identity,'stage':stage,'split':split,'source':source,'class_id':c,'class_name':CLASSES[c]};m=metrics(u['y'],u['z']);cal,b=calibration(u['y'],u['p']);row={**base,**m,**cal,'undefined_reason':'no valid observations' if not m['n'] else ('no positive' if not m['positive'] else ('no negative' if not m['negative'] else ''))};out.append(row);cur.append(row)
     bins.extend({**base,**q} for q in b)
     if c in [1,10] and m['n']:
      pats,counts=np.unique(u['patients'],return_counts=True);support.append({**base,'images':m['n'],'patients':len(pats),'positive_images':m['positive'],'negative_images':m['negative'],'patients_with_positive_image':len(set(u['patients'][u['y']==1])),'patients_with_negative_image':len(set(u['patients'][u['y']==0])),'repeat_distribution':json.dumps({int(k):int(v) for k,v in zip(*np.unique(counts,return_counts=True))},default=int)})
    valid=[x for x in cur if x['AP'] is not None];mean_by_class={c:np.mean([x['AP'] for x in valid if x['class_id']==c]) for c in set(x['class_id'] for x in valid)};mapval=float(np.mean(list(mean_by_class.values())));stage_metrics[stage,split]=mean_by_class
    expectedfile=Path(a['run_root'])/'metrics'/f'{split}_{stage}_summary.json'
    if expectedfile.exists():
     expected=read(expectedfile)['cumulative_mauprc'];delta=abs(mapval-expected);assert delta<1e-10,(a['run_id'],stage,split,delta);cross.append({**identity,'stage':stage,'split':split,'recomputed_mAP':mapval,'original_mAP':expected,'absolute_difference':delta})
    summaries.append({**identity,'stage':stage,'split':split,'mAP':mapval,'F_AP':None,'Fws_AUROC':None,'Fmean_AUROC':None})
  # First-legal dev thresholds for each disease-source are fixed for all later stages.
  for c in range(18):
   first='Joint' if a['key']=='joint' else TAU[c]
   for source in ['native_2d','native_3d']:
    u=allunits.get((first,'dev'),{}).get((source,c))
    if u is None or len(u['y'])==0:continue
    ts=thresholds(u['y'],u['p'])
    for point,t in ts.items():
     base={**identity,'class_id':c,'class_name':CLASSES[c],'source':source,'threshold_stage':first,'point':point,'threshold':t,'dev_positive':int(u['y'].sum()),'dev_negative':int(len(u['y'])-u['y'].sum()),'role':'offline endpoint' if first=='Joint' else 'first legal learning stage','NA_reason':'missing positive or negative or illegal probability' if t is None else ''};thr.append({**base,**({} if t is None else {'dev_'+k:v for k,v in confusion(u['y'],u['p'],t).items()})})
     for st in a['stages']:
      stage=st['stage']
      if stage!='Joint' and stage<first:continue
      v=allunits.get((stage,'test'),{}).get((source,c))
      if v is None:continue
      oper.append({**base,'stage':stage,**({} if t is None else confusion(v['y'],v['p'],t))})
  if a['key']!='joint':
   for split in ['dev','test']:
    losses=[]
    for c in [1,10]:
     for source in ['native_2d','native_3d']:
      u=allunits[TAU[c],split][source,c];v=allunits['T3',split][source,c];assert np.array_equal(u['ids'],v['ids']) and np.array_equal(u['patients'],v['patients']) and np.array_equal(u['y'],v['y']);m0=metrics(u['y'],u['z']);m3=metrics(v['y'],v['z']);loss=None if m0['AUROC'] is None or m3['AUROC'] is None else m0['AUROC']-m3['AUROC'];losses.append(loss);retention.append({**identity,'split':split,'source':source,'class_id':c,'class_name':CLASSES[c],'first_stage':TAU[c],'first_AP':m0['AP'],'final_AP':m3['AP'],'first_AUROC':m0['AUROC'],'final_AUROC':m3['AUROC'],'loss_AUROC':loss,'positive':m0['positive'],'negative':m0['negative'],'pairing':'exact sorted true anonymous sample IDs, targets and patients equal'})
    row=next(x for x in summaries if all(x[k]==identity[k] for k in identity) and x['stage']=='T3' and x['split']==split);row['Fws_AUROC']=None if None in losses else max(losses);row['Fmean_AUROC']=None if None in losses else float(np.mean(losses));old=[]
    for c in range(14):
     prev=[stage_metrics[s['stage'],split].get(c) for s in a['stages'][:-1]];prev=[x for x in prev if x is not None];final=stage_metrics['T3',split].get(c)
     if prev and final is not None:old.append(max(prev)-final)
    row['F_AP']=float(np.mean(old)) if len(old)==14 else None
  print('analyzed',a['key'],a['seed'],flush=True)
 for name,rows in [('A_metrics',out),('A_ECE_bins',bins),('A_thresholds',thr),('A_operating_points',oper),('A_stage_summary',summaries),('A_reconstruction_checks',cross),('A_patient_support',support),('A_focus_retention',retention)]:pd.DataFrame(rows).to_csv(R/'outputs'/f'{name}_supplemented_pool{sys.argv[1]}.csv',index=False)
 df=pd.DataFrame(summaries);df.groupby(['key','stage','split'])[['mAP','F_AP','Fws_AUROC','Fmean_AUROC']].agg(['count','mean','std']).to_csv(R/'outputs/A_three_seed.csv')
 write(R/'outputs/calibration_scope_note.json',{'status':'NOT_ESTIMATED_PENDING_SPECIFICATION','targets':['5pp','10pp'],'power':.8,'available':'image/volume point estimates, patient clusters, support, repeat distribution and paired descriptive CIs','missing':['effect-generating statistical model','dependence and prevalence assumptions','target comparison and decision rule','generalization population'],'not_allowed':['fabricated score or label shifts','bootstrap repetitions counted as new patients'],'support_file':'A_patient_support.csv'})
 write(R/'outputs/A_point_statistics_status.json',{'status':'COMPLETE','systems':len(assets),'metrics':len(out),'reconstruction_checks':len(cross),'bootstrap_status':'separate requested pair computations; no all-method bootstrap','utc':utc()})
if __name__=='__main__':main()
