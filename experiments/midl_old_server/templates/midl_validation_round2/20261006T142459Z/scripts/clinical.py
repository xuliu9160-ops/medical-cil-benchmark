from analysis_core import *
def main(pool):
 start=time.monotonic();assets=catalog(pool==20);lookup={(a['seed'],a['key']):a for a in assets};wanted={(s,k) for s in [2027,2028,2029] for k in ['mas','mas_lambda_0p5','mas_lambda_0p25','si']}
 for p in [14,20]:
  lock=R/'outputs'/f'pool{p}_selection_lock.json'
  if p>pool or not lock.exists():continue
  wanted.update((q['seed'],q['key']) for q in read(lock)['selections'] if q['status']=='SELECTED' and q['criterion'] in ['max_mAP','constrained'] and q['epsilon']==.02)
 thresholds_old=pd.read_csv(V/'outputs/A_thresholds.csv',float_precision='round_trip');flips=[];operations=[];thresholdrows=[]
 for seed,key in sorted(wanted):
  a=lookup[seed,key]
  for source,c in CELLS:
   first=TAU[c];u=units(a,first,'test')[source,c];v=units(a,'T3','test')[source,c];paired(u,v);dev=units(a,first,'dev')[source,c];ts=thresholds(dev['y'],dev['p'])
   for wp,t in ts.items():
    old=thresholds_old[(thresholds_old.seed==seed)&(thresholds_old.key==key)&(thresholds_old.source==source)&(thresholds_old.class_id==c)&(thresholds_old.point==wp)]
    if len(old)==1:
     inherited=float(old.iloc[0].threshold);assert t==inherited;t=inherited
    identity={'key':key,'seed':seed,'source':source,'class_id':c,'class_name':CLASSES[c],'first_stage':first,'point':wp,'threshold':t,'threshold_source':'first legal internal dev','unit':'image_or_volume'};thresholdrows.append(identity)
    if t is None:flips.append({**identity,'status':'INDETERMINATE'});continue
    positive=u['y']==1;oldpositive=u['p']>=t;newpositive=v['p']>=t;n=int(positive.sum());lost=int((positive&oldpositive&~newpositive).sum());gained=int((positive&~oldpositive&newpositive).sum());both=int((positive&oldpositive&newpositive).sum());neither=int((positive&~oldpositive&~newpositive).sum());oldtp=lost+both;newtp=gained+both
    assert lost+gained+both+neither==n
    cf0=confusion(u['y'],u['p'],t);cf3=confusion(v['y'],v['p'],t);diff=cf3['sensitivity']-cf0['sensitivity'] if n else None
    if n:assert abs(diff-(gained-lost)/n)<1e-12
    flips.append({**identity,'status':'VALID','positive_records':n,'old1_new1':both,'old1_new0':lost,'old0_new1':gained,'old0_new0':neither,'old_true_positives':oldtp,'new_true_positives':newtp,'lost_over_all_positive':lost/n if n else None,'lost_over_old_true_positive':lost/oldtp if oldtp else None,'gained_over_all_positive':gained/n if n else None,'sensitivity_change':diff})
    for stage,cf in [(first,cf0),('T3',cf3)]:operations.append({**identity,'stage':stage,**cf})
 pd.DataFrame(flips).to_csv(R/'outputs'/f'pool{pool}_negative_flips.csv',index=False);pd.DataFrame(operations).to_csv(R/'outputs'/f'pool{pool}_selected_operating_points.csv',index=False);pd.DataFrame(thresholdrows).to_csv(R/'outputs'/f'pool{pool}_selected_thresholds.csv',index=False)
 joint=[];proof=[]
 for seed in [2027,2028,2029]:
  ft=lookup[seed,'vanilla'];off=lookup[seed,'joint'];manifest=read(Path(ft['run_root'])/'run_manifest.json');h=manifest['stage_anchors']['T0'];expected=(read(R/'evidence'/f'ewc_s{seed}_T0_audit.json')['model_sha256'] if seed!=2027 else read(V/'evidence/ewc_T0_audit.json')['model_sha256']);assert h==expected,(seed,h,expected);proof.append({'seed':seed,'adopted_FT':ft['run_root'],'common_T0_model_sha256':h,'verified_against':'same-seed full T0 audit','T0_test_prediction_sha256':sha(info(ft,'T0','test')['path']),'T0_dev_prediction_sha256':sha(info(ft,'T0','dev')['path'])})
  for c in range(6):
   for source in SOURCES:
    dev=units(ft,'T0','dev').get((source,c));u=units(ft,'T0','test').get((source,c));v=units(off,'Joint','test').get((source,c))
    if dev is None or u is None or v is None or not len(u['y']):continue
    paired(u,v)
    for wp,t in thresholds(dev['y'],dev['p']).items():
     if t is None:continue
     m0=metrics(u['y'],u['z']);m1=metrics(v['y'],v['z']);cf0=confusion(u['y'],u['p'],t);cf1=confusion(v['y'],v['p'],t);positive=u['y']==1;p0=u['p']>=t;p1=v['p']>=t;lost=int((positive&p0&~p1).sum());gained=int((positive&~p0&p1).sum());n=int(positive.sum());oldtp=cf0['TP'];row={'seed':seed,'class_id':c,'class_name':CLASSES[c],'source':source,'point':wp,'threshold':t,'threshold_model':'adopted vanilla common T0','old_AUROC':m0['AUROC'],'Joint_AUROC':m1['AUROC'],'AUROC_change':m1['AUROC']-m0['AUROC'] if m0['AUROC'] is not None and m1['AUROC'] is not None else None,'old_sensitivity':cf0['sensitivity'],'Joint_sensitivity':cf1['sensitivity'],'old_specificity':cf0['specificity'],'Joint_specificity':cf1['specificity'],'positive_records':n,'old1_new1':int((positive&p0&p1).sum()),'old1_new0':lost,'old0_new1':gained,'old0_new0':int((positive&~p0&~p1).sum()),'lost_over_all_positive':lost/n if n else None,'lost_over_old_true_positive':lost/oldtp if oldtp else None,'gained_over_all_positive':gained/n if n else None,'Joint_role':'full-data retraining reference; not theoretical upper bound'}
     if n:assert abs(cf1['sensitivity']-cf0['sensitivity']-(gained-lost)/n)<1e-12
     joint.append(row)
 pd.DataFrame(joint).to_csv(R/'outputs/Joint_common_T0_update.csv',index=False);write(R/'evidence/Joint_common_T0_proof.json',proof)
 write(R/'outputs'/f'clinical{pool}_completion.json',{'status':'COMPLETE','utc':utc(),'negative_flip_config_seed_count':len(wanted),'negative_flip_rows':len(flips),'Joint_T0_rows':len(joint),'seconds':time.monotonic()-start,'no_PE_T0_Joint':True,'no_patient_detection_labels':True})
if __name__=='__main__':main(int(sys.argv[1]))
