from gcommon import *
import numpy as np,collections,time
from sklearn.metrics import roc_auc_score,average_precision_score

def metric(y,p):
 y=np.asarray(y);p=np.asarray(p);pos=int(y.sum());neg=len(y)-pos
 return {'AP':float(average_precision_score(y,p)) if pos else None,'AUROC':float(roc_auc_score(y,p)) if pos and neg else None,'positive':pos,'negative':neg}
def ci(a,reps):
 a=np.asarray(a,dtype=float)[:reps];ok=a[np.isfinite(a)];lo,hi=np.quantile(ok,[.025,.975],method='linear') if len(ok)>=2 else (None,None)
 return {'lower':None if lo is None else float(lo),'upper':None if hi is None else float(hi),'valid':len(ok),'invalid':reps-len(ok),'replicates':reps,'method':'patient_cluster_percentile_linear','reason':None if len(ok)>=2 else 'INSUFFICIENT_FINITE_DRAWS'}
def weights(patients,seed,reps=10000):
 pop,idx=np.unique(patients,return_inverse=True);rng=np.random.Generator(np.random.PCG64(seed));w=np.empty((reps,len(patients)),np.uint16)
 for i in range(reps):w[i]=np.bincount(rng.integers(0,len(pop),len(pop)),minlength=len(pop))[idx]
 return w,pop
def weighted_metrics(y,p,w):
 order=np.argsort(-p,kind='stable');v=p[order];y=y[order];starts=np.r_[0,np.flatnonzero(v[1:]!=v[:-1])+1];out=[]
 if not len(y):return np.full((len(w),2),np.nan)
 for begin in range(0,len(w),128):
  ww=w[begin:begin+128,order].astype(np.float64);pos=np.add.reduceat(ww*y,starts,axis=1);neg=np.add.reduceat(ww*(1-y),starts,axis=1);tp=np.cumsum(pos,axis=1);fp=np.cumsum(neg,axis=1);P=tp[:,-1];N=fp[:,-1]
  with np.errstate(divide='ignore',invalid='ignore'):
   ap=(np.divide(tp,tp+fp,out=np.zeros_like(tp),where=(tp+fp)>0)*pos).sum(1)/P;auc=(pos*(N[:,None]-fp+.5*neg)).sum(1)/(P*N)
  out.append(np.column_stack([ap,auc]))
 return np.concatenate(out)
def safe_diff(a,b):return None if a is None or b is None else float(a-b)
def three_seed(rows,groups,metrics):
 grouped=collections.defaultdict(list)
 for r in rows:grouped[tuple(r.get(k) for k in groups)].append(r)
 out=[]
 for k,rs in grouped.items():
  row=dict(zip(groups,k))
  for m in metrics:
   values=[r.get(m) for r in rs];good=len(rs)==3 and {r['seed'] for r in rs}=={2027,2028,2029} and all(v is not None for v in values)
   row[m+'_mean']=float(np.mean(values)) if good else None;row[m+'_sample_SD']=float(np.std(values,ddof=1)) if good else None
  row['seed_count']=len(rs);row['reason']=None if len(rs)==3 else 'NOT_ALL_THREE_SEEDS';out.append(row)
 return out

def main():
 start=time.monotonic();cpu=time.process_time();cohort=read(R/'private/cohort.frozen.json');slots=read(R/'private/model_identity.verified.json');mapping=read(R/'label_mapping.frozen.json')['targets'];selection=read(R/'selection_mapping.frozen.json');selected={(s['key'],s['seed']) for s in selection};pred={'RAD_CT':{},'CheXpert_CXR':{}};checks=[]
 tasks=read(R/'queue/gpu/tasks.json');cost=[]
 for t in tasks:
  rec=read(R/'queue/gpu'/(t['task_id']+'.json'));p=R/'private/predictions'/(t['task_id']+'.npy');assert rec['status']=='COMPLETE' and rec['inference_freeze_sha256']==sha(R/'inference_freeze.json') and rec['prediction_sha256']==sha(p)
  a=np.load(p,allow_pickle=False);assert a.shape[0]==len(cohort) and np.isfinite(a).all()
  for sid in t['slots']:pred['RAD_CT'][sid]=a
  cost.append(rec)
 for r in read(R/'private/cxr_reuse/manifest.json'):
  p=R/r['R_prediction'];assert sha(p)==r['sha256'];pred['CheXpert_CXR'][r['slot_id']]=np.load(p,allow_pickle=False)
 assert len(pred['RAD_CT'])==len(pred['CheXpert_CXR'])==63
 studies=read(R/'private/cxr_reuse/studies.json');oldclasses=read(R/'private/cxr_reuse/original_plan.json')['classes'];jmap={c['name']:i for i,c in enumerate(oldclasses)}
 patients={'RAD_CT':np.array([c['patient_id'] for c in cohort]),'CheXpert_CXR':np.array([s['patient'] for s in studies])};target={};masks={};W={};populations={}
 for source in patients:
  W[source],populations[source]=weights(patients[source],6406114 if source=='RAD_CT' else 6406115)
  for name in mapping:
   if source=='RAD_CT':v=[c['targets'][name] for c in cohort];m=np.array([v is not None for v in v]);y=np.array([0 if a is None else a for a in v],np.int8)
   else:j=jmap[name];m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies],np.int8)
   target[source,name]=y;masks[source,name]=m
 write('evidence/gpu/bootstrap_identity.json',{'utc':utc(),'RAD_patients':len(populations['RAD_CT']),'CXR_patients':len(populations['CheXpert_CXR']),'RAD_weights_sha256':hashlib.sha256(W['RAD_CT'].tobytes()).hexdigest(),'CXR_weights_sha256':hashlib.sha256(W['CheXpert_CXR'].tobytes()).hexdigest(),'independent_sources':True,'same_source_weights_shared_across_models_stages_seeds':True,'primary_reps':10000,'descriptive_reps':1000,'no_redraw_on_degeneracy':True})
 # Cache rank computations by actual prediction identity, disease and source, preserving T0 aliases.
 metric_cache={};units={};stage_rows=[]
 for source in pred:
  for s in slots:
   sid=s['slot_id'];a=pred[source][sid]
   for name,mapping_row in mapping.items():
    cid=mapping_row['global_class_id'];m=masks[source,name];y=target[source,name][m];base={'source':source,'key':s['key'],'seed':s['seed'],'stage':s['stage'],'disease':name,'global_class_id':cid,'scans_or_studies':int(m.sum()),'patients':len(set(patients[source][m])),'unknown':int((~m).sum())}
    if cid not in s['seen_class_indices']:
     stage_rows.append({**base,'AP':None,'AUROC':None,'reason':'NOT_INTRODUCED','positive':int(y.sum()),'negative':int(len(y)-y.sum())});continue
    p=a[m,cid];nrep=10000 if (name in ['Cardiomegaly','Pleural Effusion'] and s['stage'] in [mapping_row['first_legal_stage'],'T3']) or ((s['key'],s['seed']) in selected and s['stage']=='T3') else 1000
    key=(source,hashlib.sha256(p.tobytes()).hexdigest(),name,nrep)
    if key not in metric_cache:
     point=metric(y,p);boot=weighted_metrics(y,p,W[source][:nrep,m]);metric_cache[key]=(point,boot)
     print('RANK',source,sid,name,nrep,flush=True)
    point,boot=metric_cache[key];units[source,s['key'],s['seed'],s['stage'],name]={'point':point,'boot':boot,'p':p,'y':y,'mask':m}
    stage_rows.append({**base,**point,'AP_CI':ci(boot[:,0],1000),'AUROC_CI':ci(boot[:,1],1000),'reason':None})
 # Verify reused CXR endpoint metrics against the already completed E/X outputs.
 if (R/'private/cxr_reuse/original_metrics.json').exists():
  original={(r['key'],int(r['seed']),r['stage'],r['class_name']):r for r in read(R/'private/cxr_reuse/original_metrics.json')}
  for row in stage_rows:
   if row['source']!='CheXpert_CXR' or row.get('reason')=='NOT_INTRODUCED':continue
   ref=original[row['key'],row['seed'],row['stage'],row['disease']]
   for m in ['AP','AUROC']:
    if row[m] is not None:assert abs(row[m]-float(ref[m]))<1e-10,('CXR metric mismatch',row['key'],row['seed'],row['stage'],row['disease'],m)
  write('evidence/gpu/CXR_original_metric_crosscheck.json',{'status':'PASS','utc':utc(),'new_CXR_forwards':0})
 csvout('stage_metrics',stage_rows)
 systems=sorted({(s['key'],s['seed']) for s in slots if s['stage']!='Joint'});retention=[];delta={};loss={};finalap={};macro=[]
 for source in pred:
  for key,seed in systems:
   for name,mapping_row in mapping.items():
    first=units[source,key,seed,mapping_row['first_legal_stage'],name];last=units[source,key,seed,'T3',name];n=min(len(first['boot']),len(last['boot']));d=last['boot'][:n,1]-first['boot'][:n,1];point=safe_diff(last['point']['AUROC'],first['point']['AUROC']);delta[source,key,seed,name]=(point,d)
    retention.append({'source':source,'key':key,'seed':seed,'disease':name,'anchor':mapping_row['first_legal_stage'],'first_AP':first['point']['AP'],'final_AP':last['point']['AP'],'delta_AP':safe_diff(last['point']['AP'],first['point']['AP']),'first_AUROC':first['point']['AUROC'],'final_AUROC':last['point']['AUROC'],'delta_AUROC':point,'delta_AUROC_CI':ci(d,1000)})
   ds=[delta[source,key,seed,name] for name in ['Cardiomegaly','Pleural Effusion']];loss[source,key,seed]=(max(-d[0] for d in ds) if all(d[0] is not None for d in ds) else None,np.maximum(-ds[0][1],-ds[1][1]))
   cells=[units[source,key,seed,'T3',name] for name in mapping];aps=[c['point']['AP'] for c in cells];n=min(len(c['boot']) for c in cells);bp=np.mean([c['boot'][:n,0] for c in cells],axis=0);finalap[source,key,seed]=(float(np.mean(aps)) if all(a is not None for a in aps) else None,bp)
   macro.append({'source':source,'key':key,'seed':seed,'fixed_K':5,'label_set':'five shared operational mappings; not original18','final_macro_AP':finalap[source,key,seed][0],'final_macro_AP_CI':ci(bp,1000),'CM_PE_worst_signed_loss':loss[source,key,seed][0],'worst_loss_CI':ci(loss[source,key,seed][1],1000)})
 csvout('retention',retention);csvout('final_fixed5_capability',macro)
 contrasts=[];paircheck=[]
 def independent_auc(y,p):
  pos=p[y==1];neg=p[y==0];return float(np.mean((pos[:,None]>neg[None,:])+.5*(pos[:,None]==neg[None,:]))) if len(pos) and len(neg) else None
 for seed in [2027,2028,2029]:
  for name in ['Cardiomegaly','Pleural Effusion']:
   for key in ['mas_lambda_0p25','mas_lambda_0p5']:
    a,da=delta['RAD_CT',key,seed,name];b,db=delta['RAD_CT','mas',seed,name];reps=10000 if key=='mas_lambda_0p25' and name=='Cardiomegaly' else 1000;point=safe_diff(a,b)
    contrasts.append({'source':'RAD_CT','key':key,'reference':'mas','seed':seed,'disease':name,'contrast':'delta_weak_minus_delta_MAS1','estimate':point,'role':'primary' if reps==10000 else 'secondary','CI':ci(da-db,reps)})
    tau=mapping[name]['first_legal_stage'];vals=[]
    for k,st in [(key,'T3'),(key,tau),('mas','T3'),('mas',tau)]:u=units['RAD_CT',k,seed,st,name];vals.append(independent_auc(u['y'],u['p']))
    value=vals[0]-vals[1]-vals[2]+vals[3];assert abs(value-point)<1e-12;paircheck.append({'key':key,'seed':seed,'disease':name,'independent_point':value,'reported':point,'error':abs(value-point)})
 csvout('paired_MAS_contrasts',contrasts);csvout('paired_point_verification',paircheck)
 # Fixed CT work points: positive transition table, explicit denominators and signed identity.
 thresholds=list(csv.DictReader((R/'outputs/internal_CT_thresholds.frozen.csv').open()));work=[];flipcheck=[]
 for q in thresholds:
  key=q['key'];seed=int(q['seed']);name=q['class_name'];tau=q['threshold_stage'];u=units['RAD_CT',key,seed,tau,name];v=units['RAD_CT',key,seed,'T3',name];y=u['y'];a=u['p']>=float(q['threshold']);b=v['p']>=float(q['threshold']);pos=y==1;neg=y==0;P=int(pos.sum());N=int(neg.sum());cells={f'old_{i}_new_{j}':int((pos&(a==i)&(b==j)).sum()) for i in [0,1] for j in [0,1]};lost=cells['old_1_new_0'];gained=cells['old_0_new_1'];oldtp=int((pos&a).sum());newtp=int((pos&b).sum());oldtn=int((neg&~a).sum());newtn=int((neg&~b).sum());change=(newtp-oldtp)/P
  assert abs(change-(gained-lost)/P)<1e-14 and sum(cells.values())==P
  vectors={'old_sensitivity':pos&a,'final_sensitivity':pos&b,'old_specificity':neg&~a,'final_specificity':neg&~b,'lost_over_all_positive':pos&a&~b,'gained_over_all_positive':pos&~a&b,'lost_over_old_true_positive':pos&a&~b}
  w=W['RAD_CT'][:1000,u['mask']].astype(float);pd=w@pos;nd=w@neg;od=w@(pos&a);bs={}
  for label,vector in vectors.items():
   den=nd if 'specificity' in label else od if label=='lost_over_old_true_positive' else pd
   with np.errstate(divide='ignore',invalid='ignore'):bs[label]=(w@vector)/den
  row={'key':key,'seed':seed,'disease':name,'point':q['point'],'threshold':float(q['threshold']),'threshold_source':'internal CT dev volume','anchor':tau,'positive':P,'negative':N,**cells,'old_sensitivity':oldtp/P,'final_sensitivity':newtp/P,'sensitivity_change':change,'old_specificity':oldtn/N,'final_specificity':newtn/N,'specificity_change':(newtn-oldtn)/N,'lost_over_all_positive':lost/P,'lost_over_old_true_positive':lost/oldtp if oldtp else None,'gained_over_all_positive':gained/P,'CI':{k:ci(arr,1000) for k,arr in bs.items()},'change_CI':ci(bs['final_sensitivity']-bs['old_sensitivity'],1000)};work.append(row)
  counted=collections.Counter((int(aa),int(bb)) for yy,aa,bb in zip(y,a,b) if yy==1);assert all(counted[i,j]==cells[f'old_{i}_new_{j}'] for i in [0,1] for j in [0,1]);flipcheck.append({'key':key,'seed':seed,'disease':name,'point':q['point'],'independent_cells_match':True,'negative_flip_identity_error':abs(change-(gained-lost)/P)})
 csvout('operating_points',work);csvout('negative_flip_verification',flipcheck)
 four={};fourrows=[];four_boot={}
 for key,seed in systems:
  cells=[delta[source,key,seed,name] for source in ['CheXpert_CXR','RAD_CT'] for name in ['Cardiomegaly','Pleural Effusion']];complete=all(c[0] is not None for c in cells);points=np.array([-c[0] for c in cells]) if complete else None;draws=np.stack([-c[1] for c in cells]);ws=np.max(draws,axis=0);mn=np.mean(draws,axis=0)
  row={'key':key,'seed':seed,'status':'AVAILABLE' if complete else 'NA_MISSING_CELL','Fws_ext':float(np.max(points)) if complete else None,'Fmean_ext':float(np.mean(points)) if complete else None,'Fws_CI':ci(ws,1000),'Fmean_CI':ci(mn,1000)}
  for label,c in zip(['CM_CXR','PE_CXR','CM_CT','PE_CT'],cells):row[label+'_signed_loss']=None if c[0] is None else -c[0]
  four[key,seed]=(row,ws,mn);fourrows.append(row);four_boot[key+'_'+str(seed)]=draws
 csvout('four_cell_external',fourrows)
 # Anonymous per-replicate aggregate losses allow independent max/mean recomputation; no patients or per-case predictions.
 np.savez_compressed(R/'outputs/external/four_cell_bootstrap_losses.npz',**four_boot)
 pairs=[];chosen=[]
 selindex={(q['pool'],q['seed'],q['criterion']):q['key'] for q in selection}
 for q in selection:
  k=q['key'];sd=q['seed'];chosen.append({'pool':q['pool'],'seed':sd,'criterion':q['criterion'],'key':k,'CT_final_fixed5_AP':finalap['RAD_CT',k,sd][0],'CXR_final_fixed5_AP':finalap['CheXpert_CXR',k,sd][0],'CT_worst_loss':loss['RAD_CT',k,sd][0],**{x:four[k,sd][0][x] for x in ['Fws_ext','Fmean_ext']}})
 for pool in [14,20]:
  for seed in [2027,2028,2029]:
   a=selindex[pool,seed,'max_mAP'];b=selindex[pool,seed,'constrained'];row={'pool':pool,'seed':seed,'max_mAP_key':a,'constrained_key':b,'epsilon':.02}
   for source,abbr in [('RAD_CT','CT'),('CheXpert_CXR','CXR')]:
    av,ad=finalap[source,a,seed];bv,bd=finalap[source,b,seed];row[abbr+'_fixed5_AP_cost']=safe_diff(av,bv);row[abbr+'_fixed5_AP_cost_CI']=ci(ad-bd,10000);av,ad=loss[source,a,seed];bv,bd=loss[source,b,seed];row[abbr+'_retention_gain']=safe_diff(av,bv);row[abbr+'_retention_gain_CI']=ci(ad-bd,10000)
    for name,short in [('Cardiomegaly','CM'),('Pleural Effusion','PE')]:
     ua=units[source,a,seed,'T3',name];ub=units[source,b,seed,'T3',name];row[abbr+'_'+short+'_AP_cost']=safe_diff(ua['point']['AP'],ub['point']['AP']);row[abbr+'_'+short+'_AP_cost_CI']=ci(ua['boot'][:,0]-ub['boot'][:,0],10000)
   fa,wa,ma=four[a,seed];fb,wb,mb=four[b,seed];row['Fws_ext_gain']=safe_diff(fa['Fws_ext'],fb['Fws_ext']);row['Fws_ext_gain_CI']=ci(wa-wb,10000);row['Fmean_ext_gain']=safe_diff(fa['Fmean_ext'],fb['Fmean_ext']);row['Fmean_ext_gain_CI']=ci(ma-mb,10000);pairs.append(row)
 csvout('selected_endpoints',chosen);csvout('selection_consequences',pairs)
 csvout('stage_three_seed',three_seed(stage_rows,['source','key','stage','disease'],['AP','AUROC']));csvout('retention_three_seed',three_seed(retention,['source','key','disease'],['first_AUROC','final_AUROC','delta_AUROC']));csvout('contrast_three_seed',three_seed(contrasts,['source','key','reference','disease'],['estimate']));csvout('four_cell_three_seed',three_seed(fourrows,['key'],['Fws_ext','Fmean_ext']));csvout('selection_three_seed',three_seed(pairs,['pool'],['CT_fixed5_AP_cost','CT_retention_gain','CXR_fixed5_AP_cost','CXR_retention_gain','Fws_ext_gain','Fmean_ext_gain']))
 # Independent exact reaggregation from the exported cells and selection map.
 independent=[]
 for row in fourrows:
  a=[row[k+'_signed_loss'] for k in ['CM_CXR','PE_CXR','CM_CT','PE_CT']];assert abs(max(a)-row['Fws_ext'])<1e-14 and abs(sum(a)/4-row['Fmean_ext'])<1e-14;independent.append({'key':row['key'],'seed':row['seed'],'four_cell_reaggregation':'PASS'})
 for row in pairs:
  a=next(r for r in fourrows if r['key']==row['max_mAP_key'] and r['seed']==row['seed']);b=next(r for r in fourrows if r['key']==row['constrained_key'] and r['seed']==row['seed']);assert abs((a['Fws_ext']-b['Fws_ext'])-row['Fws_ext_gain'])<1e-14
 csvout('four_cell_verification',independent)
 csvout('inference_cost',[{k:r[k] for k in ['task_id','volume_forwards','batch_forward_calls','seconds','tail_batch','training_updates']}|{'logical_slots':len(r['slots']),'GPU_index':r['device']['index']} for r in cost])
 write('evidence/gpu/statistics_acceptance.json',{'status':'PASS','utc':utc(),'logical_slots':63,'unique_CT_forward_passes':51,'RAD_scans':len(cohort),'RAD_patients':len(populations['RAD_CT']),'CXR_studies':len(studies),'CXR_patients':len(populations['CheXpert_CXR']),'stage_rows_including_NA':len(stage_rows),'paired_point_checks':len(paircheck),'negative_flip_checks':len(flipcheck),'four_cell_checks':len(independent),'selection_pairs':len(pairs),'volume_forwards':sum(r['volume_forwards'] for r in cost),'batch_forward_calls':sum(r['batch_forward_calls'] for r in cost),'CPU_seconds':time.process_time()-cpu,'wall_seconds':time.monotonic()-start,'training_updates':0})
 print('STATISTICS_COMPLETE',flush=True)
if __name__=='__main__':main()
