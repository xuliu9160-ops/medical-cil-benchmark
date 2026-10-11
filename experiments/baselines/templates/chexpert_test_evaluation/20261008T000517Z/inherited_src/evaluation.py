"""Pure future evaluator. Caller supplies aligned arrays; no real data loaded here."""
import numpy as np
from core import metric_row,cluster_weights,percentile_ci,signed_retention,paired_auc_did,fixed_threshold_pair,positive_patient_pair,canonical_digest

def _ci(values,reps):
    return percentile_ci([np.nan if x is None else x for x in values],reps)

def three_seed_summary(rows, value_fields, group_fields):
    groups={}
    for row in rows:groups.setdefault(tuple(row.get(k) for k in group_fields),[]).append(row)
    out=[]
    for key,rs in groups.items():
        item=dict(zip(group_fields,key))
        for metric in value_fields:
            values=[r.get(metric) for r in rs]
            valid=[float(x) for x in values if x is not None and np.isfinite(x)]
            complete=len(rs)==3 and {r['seed'] for r in rs}=={2027,2028,2029} and len(valid)==3
            item[metric]={'count':len(valid),'mean':float(np.mean(valid)) if complete else None,'sample_SD':float(np.std(valid,ddof=1)) if complete else None,'reason':None if complete else 'INCOMPLETE_THREE_SEEDS'}
        out.append(item)
    return out

def evaluate_arrays(slots, studies, predictions, threshold_rows, plan):
    """predictions maps slot_id -> [all eligible studies, all global head classes].
    Missing slots become explicit NA. Inputs already study-max aggregated.
    This function is exercised only with artificial arrays in preparation.
    """
    studies=sorted([q for q in studies if q['eligible']],key=lambda q:q['study'])
    patients=np.array([q['patient'] for q in studies]);ids=[q['study'] for q in studies]
    if len(ids)!=len(set(ids)):raise ValueError('duplicate Study identity')
    desc_reps=plan['bootstrap']['descriptive_repetitions'];pair_reps=plan['bootstrap']['primary_paired_repetitions']
    dw,pop=cluster_weights(patients,desc_reps,plan['bootstrap']['descriptive_seed'])
    pw,_=cluster_weights(patients,pair_reps,plan['bootstrap']['seed'])
    thresholds={(q['key'],int(q['seed']),int(q['class_id']),q['point']):q for q in threshold_rows}
    if len(thresholds)!=len(threshold_rows):raise ValueError('duplicate threshold keys')
    metrics=[];operating=[];bins=[];retention=[];contrasts=[];flips=[];joint=[];unit={};boot={}
    for slot in slots:
        sid=slot['slot_id'];pall=predictions.get(sid);stage=slot['stage']
        if pall is not None:
            pall=np.asarray(pall,dtype=float)
            if pall.ndim!=2 or pall.shape[0]!=len(studies):raise ValueError('Study prediction shape/order mismatch')
        for j,c in enumerate(plan['classes']):
            cid=c['global_class_id'];mask=np.array([q['mask'][j] for q in studies],bool);y=np.array([q['targets'][j] for q in studies])[mask]
            learned=c['name'] in slot['learned_classes']
            p=np.full(len(y),np.nan) if pall is None or cid>=pall.shape[1] else pall[mask,cid]
            base={'key':slot['key'],'seed':slot['seed'],'stage':stage,'class_id':cid,'class_name':c['name'],'source':'CXR','subset':'test','unit':'Study_max_frontal','total_studies':len(studies),'valid_studies':len(y),'unknown_labels':len(studies)-len(y),'valid_patients':len(set(patients[mask]))}
            met=metric_row(y,p,learned);base.update(positive=met['positive'],negative=met['negative'],missing_predictions=met['missing_predictions']);row={**base,**met};bs={k:[] for k in ['AP','AUROC','ECE','Brier']}
            if learned and np.isfinite(p).all():
                for w in dw[:,mask]:
                    m=metric_row(y,p,weights=w)
                    for k in bs:bs[k].append(m[k])
                ix=np.minimum((p*10).astype(int),9)
                for k in range(10):
                    m=ix==k;bins.append({**base,'bin':k,'left':k/10,'right':(k+1)/10,'last_includes_1':k==9,'n':int(m.sum()),'mean_probability':float(p[m].mean()) if m.any() else None,'positive_rate':float(y[m].mean()) if m.any() else None})
            else:
                bs={k:[None]*desc_reps for k in bs}
            row['CI']={k:_ci(v,desc_reps) for k,v in bs.items()};metrics.append(row)
            key=(slot['key'],slot['seed'],stage,cid);unit[key]=(y,p,patients[mask],mask,met);boot[key]=bs
            if not learned:continue
            for point in ['sensitivity90','youden']:
                q=thresholds.get((slot['key'],slot['seed'],cid,point));valid=q is not None and q.get('threshold') not in [None,'']
                expected='Joint' if stage=='Joint' else c['first_legal_stage']
                if valid and q['stage_locked']!=expected:raise ValueError('wrong first-stage threshold binding')
                op={**base,'table':'Joint_own_threshold_endpoint' if stage=='Joint' else 'incremental_own_frozen_threshold','point':point,'threshold':float(q['threshold']) if valid else None,'threshold_source_stage':q['stage_locked'] if valid else None,'status':'AVAILABLE' if valid else 'MISSING_FROZEN_THRESHOLD'}
                if valid and np.isfinite(p).all():
                    stats=fixed_threshold_pair(y,p,p,op['threshold']);op.update(sensitivity=stats['old_sensitivity'],specificity=stats['old_specificity'])
                    se=[];sp=[]
                    for w in dw[:,mask]:
                        z=fixed_threshold_pair(y,p,p,op['threshold'],w);se.append(z['old_sensitivity']);sp.append(z['old_specificity'])
                    op['sensitivity_CI']=_ci(se,desc_reps);op['specificity_CI']=_ci(sp,desc_reps)
                else:op.update(sensitivity=None,specificity=None,reason='MISSING_PREDICTION_OR_THRESHOLD')
                operating.append(op)
    systems=sorted({(s['key'],s['seed']) for s in slots if s['stage']!='Joint'})
    for key,seed in systems:
        for c in plan['classes']:
            cid=c['global_class_id'];tau=c['first_legal_stage'];u0=unit.get((key,seed,tau,cid));u3=unit.get((key,seed,'T3',cid));base={'key':key,'seed':seed,'class_id':cid,'class_name':c['name'],'first_stage':tau,'final_stage':'T3','source':'CXR','unit':'Study_max_frontal'}
            if u0:base.update(valid_studies=len(u0[0]),positive=int(u0[0].sum()),negative=int(len(u0[0])-u0[0].sum()),valid_patients=len(set(u0[2])))
            for metric in ['AP','AUROC','ECE','Brier']:
                first=u0[4][metric] if u0 else None;final=u3[4][metric] if u3 else None
                row={**base,'metric':metric,'first':first,'final':final,**signed_retention(first,final,tau)}
                if row['change'] is not None:
                    b0=np.array([np.nan if x is None else x for x in boot[key,seed,tau,cid][metric]]);b3=np.array([np.nan if x is None else x for x in boot[key,seed,'T3',cid][metric]])
                    row['CI']=percentile_ci(b3-b0,desc_reps)
                retention.append(row)
            if tau=='T3':continue
            for point in ['sensitivity90','youden']:
                q=thresholds.get((key,seed,cid,point));row={**base,'point':point,'threshold_source_key':[key,seed,cid,point]}
                if not u0 or not u3 or q is None or not np.isfinite(u0[1]).all() or not np.isfinite(u3[1]).all():row.update(status='MISSING_PREDICTION_OR_THRESHOLD');flips.append(row);continue
                y,p0,pats,mask,_=u0;p3=u3[1];t=float(q['threshold']);row['threshold']=t
                row['study_counts']=fixed_threshold_pair(y,p0,p3,t);row['positive_patient_counts']=positive_patient_pair(y,p0,p3,pats,t)
                changes={k:[] for k in ['sensitivity_change','specificity_change','lost_over_all_positive','lost_over_old_true_positive']}
                # Same primary draw weights for all within-method operating-point changes.
                for w in pw[:,mask]:
                    z=fixed_threshold_pair(y,p0,p3,t,w)
                    for k in changes:changes[k].append(z[k])
                row['study_CI']={k:_ci(v,pair_reps) for k,v in changes.items()};row['status']='AVAILABLE';flips.append(row)
    for seed in plan['scope']['seeds']:
        for name in ['Cardiomegaly','Pleural Effusion']:
            c=next(q for q in plan['classes'] if q['name']==name);cid=c['global_class_id'];tau=c['first_legal_stage']
            for method in ['mas_lambda_0p25','mas_lambda_0p5']:
                keys=[(method,seed,tau,cid),(method,seed,'T3',cid),('mas',seed,tau,cid),('mas',seed,'T3',cid)];us=[unit.get(k) for k in keys]
                base={'key':method,'reference':'mas','seed':seed,'class_name':name,'source':'CXR','first_stage':tau,'contrast':'difference_in_final_minus_first','role':'primary' if method=='mas_lambda_0p25' and name=='Cardiomegaly' else 'secondary' if method=='mas_lambda_0p25' else 'supplemental','multiplicity':'unadjusted marginal 95% interval; no familywise claim'}
                present=next((u for u in us if u is not None),None)
                if present:base.update(valid_studies=len(present[0]),positive=int(present[0].sum()),negative=int(len(present[0])-present[0].sum()),valid_patients=len(set(present[2])))
                if any(u is None for u in us) or any(not np.isfinite(u[1]).all() for u in us):contrasts.append({**base,'metric':'AUROC','estimate':None,'reason':'MISSING_PREDICTION'});continue
                y=us[0][0];mask=us[0][3]
                if any(not np.array_equal(u[0],y) or not np.array_equal(u[3],mask) for u in us):raise ValueError('unpaired labels/population')
                result,_=paired_auc_did(y,*(u[1] for u in us),pw[:,mask]);contrasts.append({**base,'metric':'AUROC',**result})
                for point in ['sensitivity90','youden']:
                    qa=thresholds.get((method,seed,cid,point));qb=thresholds.get(('mas',seed,cid,point))
                    if not qa or not qb:contrasts.append({**base,'metric':'operating_points','point':point,'estimate':None,'reason':'MISSING_FROZEN_THRESHOLD'});continue
                    a=fixed_threshold_pair(y,us[0][1],us[1][1],float(qa['threshold']));b=fixed_threshold_pair(y,us[2][1],us[3][1],float(qb['threshold']))
                    draws={k:[] for k in ['sensitivity_change','specificity_change']}
                    for w in pw[:,mask]:
                        aa=fixed_threshold_pair(y,us[0][1],us[1][1],float(qa['threshold']),w);bb=fixed_threshold_pair(y,us[2][1],us[3][1],float(qb['threshold']),w)
                        for k in draws:draws[k].append(None if aa[k] is None or bb[k] is None else aa[k]-bb[k])
                    for k,v in draws.items():contrasts.append({**base,'metric':k,'point':point,'estimate':None if a[k] is None or b[k] is None else a[k]-b[k],**_ci(v,pair_reps)})
    # Separate Joint endpoint update pairs with OLD thresholds; never own-threshold mixing.
    for key,seed in systems:
        for c in plan['classes']:
            cid=c['global_class_id'];tau=c['first_legal_stage'];old=unit.get((key,seed,tau,cid));new=unit.get(('joint',seed,'Joint',cid))
            for point in ['sensitivity90','youden']:
                q=thresholds.get((key,seed,cid,point));row={'table':'Joint_shared_old_threshold_update','key':key,'seed':seed,'class_name':c['name'],'first_stage':tau,'point':point,'threshold_source_key':[key,seed,cid,point]}
                if old and new and q and np.isfinite(old[1]).all() and np.isfinite(new[1]).all():
                    t=float(q['threshold']);row.update(threshold=t,study_counts=fixed_threshold_pair(old[0],old[1],new[1],t),positive_patient_counts=positive_patient_pair(old[0],old[1],new[1],old[2],t),status='AVAILABLE')
                else:row.update(status='MISSING_PREDICTION_OR_FROZEN_THRESHOLD')
                joint.append(row)
    return {'stage_metrics':metrics,'ECE_bins':bins,'operating_points':operating,'retention':retention,'paired_contrasts':contrasts,'negative_flips':flips,'Joint_shared_old_threshold':joint,'stage_three_seed':three_seed_summary(metrics,['AP','AUROC','ECE','Brier'],['key','stage','class_name']),'contrast_three_seed':three_seed_summary(contrasts,['estimate'],['key','reference','class_name','metric','point']),'retention_three_seed':three_seed_summary(retention,['change'],['key','class_name','metric']),'bootstrap_identity':{'original_patients':len(pop),'original_studies':len(studies),'paired_draws':pair_reps,'descriptive_draws':desc_reps,'shared_across_all_stages_methods_and_seeds':True,'patient_order_sha256':canonical_digest(pop.tolist())}}
