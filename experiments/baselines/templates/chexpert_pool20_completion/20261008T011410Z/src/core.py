"""Pure CPU statistics and data rules. No I/O, model imports, or work at import."""
import hashlib
import json
import re
import numpy as np

CLASSES = ['Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion','Consolidation']

def parse_label(value):
    # Explicit encoding whitelist; the zero returned for unknown is NEVER observed.
    if isinstance(value, (bool, np.bool_)):
        return int(value), True
    if value is None:
        return 0, False
    s = str(value).strip().lower()
    if s in ('1', '1.0', 'true'):
        return 1, True
    if s in ('0', '0.0', 'false'):
        return 0, True
    return 0, False

def filename_view(name):
    m = re.fullmatch(r'view[1-9][0-9]*_(frontal|lateral)\.jpg', name)
    return m.group(1) if m else 'unknown'

def study_max(probabilities, study_ids, patient_ids):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or len(p) != len(study_ids) or len(p) != len(patient_ids):
        raise ValueError('shape mismatch')
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('invalid/missing probability; no silent imputation')
    keys = sorted(set(study_ids))
    output, patients = [], []
    for key in keys:
        idx = np.flatnonzero(np.asarray(study_ids) == key)
        ids = {patient_ids[i] for i in idx}
        if len(ids) != 1:
            raise ValueError('study has conflicting patients')
        output.append(p[idx].max(axis=0)); patients.append(next(iter(ids)))
    return keys, patients, np.asarray(output)

def cluster_weights(patient_ids, repetitions, seed):
    """All studies of a patient get the same multiplicity; original n unchanged."""
    population, inv = np.unique(np.asarray(patient_ids), return_inverse=True)
    if not len(population):
        raise ValueError('empty patient population')
    w = np.random.default_rng(seed).multinomial(len(population), np.full(len(population), 1/len(population)), size=repetitions)
    return w[:, inv], population

def binary_rank_scores(y,p,w):
    """Weighted tie-correct AP/AUROC; same non-interpolated AP semantics as B.
    Only numpy, avoiding optional pandas/Arrow allocator background threads.
    """
    y=np.asarray(y);p=np.asarray(p,dtype=float);w=np.asarray(w,dtype=float)
    order=np.argsort(p,kind='stable');score=p[order];yy=y[order];ww=w[order]
    starts=np.r_[0,np.flatnonzero(np.diff(score))+1]
    positive=np.add.reduceat(ww*yy,starts);negative=np.add.reduceat(ww*(1-yy),starts)
    pos=positive.sum();neg=negative.sum()
    auc=float(np.sum(positive*(np.cumsum(negative)-negative+.5*negative))/(pos*neg))
    pos_desc=positive[::-1];total_desc=(positive+negative)[::-1]
    cp=np.cumsum(pos_desc);ct=np.cumsum(total_desc)
    precision=np.divide(cp,ct,out=np.zeros_like(cp),where=ct>0)
    ap=float(np.sum(pos_desc*precision)/pos)
    return ap,auc

def metric_row(y, p, learned=True, weights=None):
    y=np.asarray(y); p=np.asarray(p,dtype=float)
    if y.shape != p.shape or y.ndim != 1 or not np.isin(y,[0,1]).all():
        raise ValueError('invalid label/score shape or unmasked labels')
    w=np.ones(len(y)) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=y.shape or not np.isfinite(w).all() or (w<0).any(): raise ValueError('invalid weights')
    n=float(w.sum()); pos=float(w@y); neg=n-pos
    out={'n':n,'positive':pos,'negative':neg,'missing_predictions':int((~np.isfinite(p)).sum()),'AP':None,'AUROC':None,'ECE':None,'Brier':None,'reason':None}
    if not learned: out['reason']='NOT_INTRODUCED'; return out
    if not np.isfinite(p).all(): out['reason']='MISSING_PREDICTION'; return out
    if ((p<0)|(p>1)).any(): raise ValueError('probability outside [0,1]')
    if n==0: out['reason']='NO_VALID_LABELS'; return out
    bins=np.minimum((p*10).astype(int),9)
    out['Brier']=float(w@((p-y)**2)/n)
    out['ECE']=float(sum(abs(w[bins==k]@(p-y)[bins==k]) for k in range(10))/n)
    if pos==0 or neg==0: out['reason']='MISSING_POSITIVE' if pos==0 else 'MISSING_NEGATIVE'; return out
    out['AP'],out['AUROC']=binary_rank_scores(y,p,w)
    return out

def percentile_ci(values, repetitions):
    v=np.asarray(values,dtype=float); v=v[np.isfinite(v)]
    out={'valid':len(v),'invalid':repetitions-len(v),'repetitions':repetitions,'lower':None,'upper':None,'confidence':.95,'method':'percentile_linear','reason':None}
    if len(v)<int(np.ceil(.9*repetitions)):out['reason']='INSUFFICIENT_VALID_RESAMPLES'
    else:out['lower'],out['upper']=map(float,np.quantile(v,[.025,.975],method='linear'))
    return out

def signed_retention(first, final, first_stage):
    if first_stage=='T3': return {'change':None,'reason':'NO_POST_INTRODUCTION_WINDOW'}
    if first is None or final is None:return {'change':None,'reason':'MISSING_METRIC'}
    return {'change':float(final-first),'reason':None}

def difference_in_differences(a_first,a_final,b_first,b_final):
    return (np.asarray(a_final)-np.asarray(a_first))-(np.asarray(b_final)-np.asarray(b_first))

def paired_auc_did(y, a0,a3,b0,b3, weights):
    arrays=[np.asarray(p,dtype=float) for p in [a0,a3,b0,b3]]
    point=[metric_row(y,p)['AUROC'] for p in arrays]
    estimate=None if None in point else float(difference_in_differences(*point))
    draws=[]
    for w in weights:
        values=[metric_row(y,p,weights=w)['AUROC'] for p in arrays]
        draws.append(np.nan if None in values else float(difference_in_differences(*values)))
    return {'estimate':estimate,**percentile_ci(draws,len(weights))}, np.asarray(draws)

def fixed_threshold_pair(y, old, new, threshold, weights=None):
    y=np.asarray(y);old=np.asarray(old,dtype=float);new=np.asarray(new,dtype=float)
    if y.shape!=old.shape or y.shape!=new.shape or not np.isin(y,[0,1]).all():raise ValueError('invalid pair')
    if not np.isfinite(old).all() or not np.isfinite(new).all() or not np.isfinite(threshold):raise ValueError('missing pair/threshold')
    if ((old<0)|(old>1)|(new<0)|(new>1)).any():raise ValueError('invalid probability')
    w=np.ones(len(y)) if weights is None else np.asarray(weights,dtype=float)
    if w.shape!=y.shape or (w<0).any() or not np.isfinite(w).all():raise ValueError('invalid weights')
    a=old>=threshold;b=new>=threshold;pos=y==1;neg=y==0
    counts={f'old_{i}_new_{j}':float(w[pos&(a==bool(i))&(b==bool(j))].sum()) for i in [0,1] for j in [0,1]}
    npos=float(w[pos].sum());nneg=float(w[neg].sum());oldtp=float(w[pos&a].sum());newtp=float(w[pos&b].sum())
    oldtn=float(w[neg&~a].sum());newtn=float(w[neg&~b].sum());lost=counts['old_1_new_0'];gained=counts['old_0_new_1']
    assert np.isclose(sum(counts.values()),npos) and np.isclose(newtp-oldtp,gained-lost)
    return {**counts,'positive':npos,'negative':nneg,'old_true_positive':oldtp,'new_true_positive':newtp,'lost_over_all_positive':lost/npos if npos else None,'lost_over_old_true_positive':lost/oldtp if oldtp else None,'old_sensitivity':oldtp/npos if npos else None,'new_sensitivity':newtp/npos if npos else None,'sensitivity_change':(newtp-oldtp)/npos if npos else None,'old_specificity':oldtn/nneg if nneg else None,'new_specificity':newtn/nneg if nneg else None,'specificity_change':(newtn-oldtn)/nneg if nneg else None}

def positive_patient_pair(y,old,new,patients,threshold):
    """Among label-positive studies, any detected study defines patient detection.
    Study metrics remain primary; no negative label is inferred across studies.
    """
    y=np.asarray(y);old=np.asarray(old);new=np.asarray(new);patients=np.asarray(patients)
    keep=y==1; ids=sorted(set(patients[keep])); a=[];b=[]
    for patient in ids:
        m=keep&(patients==patient);a.append(float(np.max(old[m])));b.append(float(np.max(new[m])))
    return fixed_threshold_pair(np.ones(len(ids),int),a,b,threshold)

def canonical_digest(value):
    return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def validate_model_identity(slot, observed_hash):
    if not slot.get('checkpoint_exists') or not slot.get('completion_confirmed'):
        raise ValueError('MODEL_MISSING_OR_INCOMPLETE')
    if not slot.get('stat_matches_frozen'):
        raise ValueError('CHECKPOINT_STAT_CHANGED')
    if not slot.get('model_tensor_sha256') or observed_hash!=slot['model_tensor_sha256']:
        raise ValueError('MODEL_HASH_MISMATCH')
    return True

def first_legal_stage(protocol, class_name):
    stages=[s['name'] for s in protocol['stages'] if class_name in s['introduced_classes']]
    if len(stages)!=1:raise ValueError('class introduction ambiguous')
    return stages[0]
