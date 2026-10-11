from evaluate_a import *
from bootstrap_a import ci, weighted as rank_weighted

def weighted(u,weights,population):
 if not len(u["y"]):return np.full((len(weights),2),np.nan)
 return rank_weighted(u,np.asarray(weights,dtype=np.float64),population)
import collections

def main():
 guard_writes();status=read(R/'outputs/B_status.json');assert status['status']=='COMPLETE_VALIDATION_TEST_WAITING_ASSET';assets=read(R/'asset_catalog.json')['assets'];records=[x for x in read(R/'private/B_validation_records.json') if x['frontal'] and len(x['zip_members'])==1];index=read(R/'private/B_input_index.json');studies=index['study_order'];indices=[[i for i,q in enumerate(records) if q['study']==s] for s in studies];pats=np.array([next(q['patient'] for q in records if q['study']==s) for s in studies]);pop=np.unique(pats);weights=np.random.default_rng(314159).multinomial(len(pop),np.full(len(pop),1/len(pop)),size=1000);iw=weights[:,np.searchsorted(pop,pats)];threshold=pd.read_csv(R/'outputs/B_internal_study_thresholds.csv',float_precision='round_trip');cost=pd.read_csv(R/'outputs/B_inference_cost.csv');unit_cache={};oper=[];ret=[];cis=[];bins=[];metric_rows=[]
 for a in assets:
  for st in a['stages']:
   stage=st['stage'];cc=cost[(cost.key==a['key'])&(cost.seed==a['seed'])&(cost.stage==stage)].iloc[0];image=np.load(R/'private/B_score_cache'/f'{cc.model_hash}_{cc.input_hash}.npy').astype(np.float64);score=np.stack([image[ix].max(axis=0) for ix in indices]);head=score.shape[1]
   for local,c in enumerate([0,1,6,10,14]):
    if c>=head:continue
    yy=[];mask=[]
    for ix in indices:
     vals={records[i]['targets'][local] for i in ix if records[i]['mask'][local]};assert len(vals)<=1;yy.append(next(iter(vals)) if vals else 0);mask.append(bool(vals))
    y=np.array(yy);mask=np.array(mask);p=score[:,c];u={'y':y[mask],'p':p[mask],'z':p[mask],'patients':pats[mask],'ids':np.asarray(studies)[mask]};unit_cache[a['key'],a['seed'],stage,c]=u;base={'key':a['key'],'seed':a['seed'],'stage':stage,'class_id':c,'class_name':CLASSES[c],'subset':'validation','unit':'study_max_frontal'}
    met=metrics(u['y'],u['p']);cal,bbins=calibration(u['y'],u['p']);boot=weighted(u,weights,pop)
    metric_rows.append({**base,**met,**cal,**{'AP_'+k:v for k,v in ci(boot[:,0]).items()},**{'AUROC_'+k:v for k,v in ci(boot[:,1]).items()},'reference_standard':'physician validation labels','reason':'' if len(u['y']) else 'NO_OBSERVED_LABELS'})
    bins.extend({**base,**q} for q in bbins)
    ww=iw[:,mask];denp=ww@u['y'];denn=ww@(1-u['y'])
    for point in ['sensitivity90','youden']:
     th=threshold[(threshold.key==a['key'])&(threshold.seed==a['seed'])&(threshold.class_id==c)&(threshold.point==point)].iloc[0];t=float(th.threshold);cf=confusion(u['y'],u['p'],t)
     with np.errstate(divide='ignore',invalid='ignore'):se=(ww@((u['p']>=t)*u['y']))/denp;sp=(ww@((u['p']<t)*(1-u['y'])))/denn
     oper.append({**base,'point':point,'threshold':t,'threshold_source_stage':th.stage_locked,**cf,**{'sensitivity_'+k:v for k,v in ci(se).items()},**{'specificity_'+k:v for k,v in ci(sp).items()}})
    # Brier/ECE bootstrap holds bins fixed; patient weights shared with AUROC/AP.
    bb=np.minimum((u['p']*10).astype(int),9);N=ww.sum(axis=1);N=np.where(N>0,N,np.nan);brier=ww@((u['p']-u['y'])**2)/N;ece=np.where(np.isfinite(N),0.,np.nan)
    for k in range(10):
     mm=bb==k
     if not mm.any():continue
     n=ww[:,mm].sum(axis=1);sum_p=ww[:,mm]@u['p'][mm];sum_y=ww[:,mm]@u['y'][mm];ece+=np.abs(sum_p-sum_y)/N
    for metric,v in [('ECE',ece),('Brier',brier)]:cis.append({**base,'metric':metric,**ci(v)})
 for a in assets:
  if a['key']=='joint':continue
  losses=[];pointloss=[]
  for c in [0,1,6,10,14]:
   u=unit_cache[a['key'],a['seed'],TAU[c],c];v=unit_cache[a['key'],a['seed'],'T3',c];assert np.array_equal(u['ids'],v['ids']) and np.array_equal(u['y'],v['y']);boot0=weighted(u,weights,pop);boot3=weighted(v,weights,pop);m0=metrics(u['y'],u['z']);m3=metrics(v['y'],v['z']);base={'key':a['key'],'seed':a['seed'],'class_id':c,'class_name':CLASSES[c],'first_stage':TAU[c],'subset':'validation','unit':'study_max_frontal','first_AP':m0['AP'],'final_AP':m3['AP'],'first_AUROC':m0['AUROC'],'final_AUROC':m3['AUROC'],'positive':m0['positive'],'negative':m0['negative']}
   for name,col in [('AP',0),('AUROC',1)]:ret.append({**base,'metric':name,'change_final_minus_first':None if m0[name] is None or m3[name] is None else m3[name]-m0[name],**ci(boot3[:,col]-boot0[:,col])})
   if c in [1,10]:losses.append(boot0[:,1]-boot3[:,1]);pointloss.append(None if m0['AUROC'] is None or m3['AUROC'] is None else m0['AUROC']-m3['AUROC'])
  cis.append({'key':a['key'],'seed':a['seed'],'subset':'validation','metric':'external_CXR_two_disease_worst_loss','estimate':None if None in pointloss else max(pointloss),'unit':'single source; distinct from internal four-cell Fws',**ci(np.max(losses,axis=0))})
 for name,data in [('B_validation_metrics',metric_rows),('B_validation_ECE_bins',bins),('B_validation_operating_points',oper),('B_validation_retention',ret),('B_validation_additional_CI',cis)]:pd.DataFrame(data).to_csv(R/'outputs'/f'{name}.csv',index=False)
 metricsdf=pd.read_csv(R/'outputs/B_validation_metrics.csv');metricsdf.groupby(['key','stage','class_name'])[['AP','AUROC','ECE','Brier']].agg(['count','mean','std']).to_csv(R/'outputs/B_three_seed.csv')
 audit=read(R/'outputs/B_asset_audit.json');gold=read(R/'evidence/B_official_test_labels.json');audit['test']['local_gold_csv']='AVAILABLE_OFFICIAL_PUBLIC_CSV';audit['test']['label_sha256']=gold['sha256'];audit['test']['rows']=gold['rows'];testrows=pd.read_csv(R/'private/chexpert_test_groundtruth.csv');teststudies=testrows.Study.astype(str).tolist();testpatient={s.split('/')[-2] for s in teststudies};valpatient={x['patient'] for x in records};audit['test']['patient_token_overlap_count']=len(testpatient&valpatient);audit['test']['cross_subset_overlap']='only official released identifier tokens compared; cannot establish real identity beyond publisher namespace';write(R/'outputs/B_asset_audit.json',audit)
 write(R/'outputs/B_completion.json',{'status':'COMPLETE_VALIDATION_TEST_WAITING_ASSET','validation_checkpoints':len(cost),'validation_studies':200,'frontal_images':202,'test_missing':'independent test images','test_labels_available':True,'RAD_performed':False,'external_double_source_Gamma':'NOT_ESTABLISHED','reference_standard':'physician labels; distinct from internal silver labels','utc':utc()});print('B final tables complete')
if __name__=='__main__':main()
