"""Paired patient bootstrap over immutable per-source evaluation cohorts."""
import numpy as np,pandas as pd

def ap_weighted(scores,targets,weights=None):
    scores=np.asarray(scores);y=np.asarray(targets,dtype=float);w=np.ones(len(y)) if weights is None else np.asarray(weights,dtype=float)
    if np.sum(w*y)<=0 or np.sum(w*(1-y))<=0:return float('nan')
    order=np.argsort(-scores,kind='stable');v=scores[order];t=y[order];w=w[order]
    ends=np.r_[np.flatnonzero(np.diff(v)!=0),len(v)-1];tp=np.cumsum(w*t)[ends];n=np.cumsum(w)[ends]
    precision=np.divide(tp,n,out=np.zeros_like(tp),where=n>0)
    return float(np.sum(np.diff(np.r_[0,tp])*precision)/tp[-1])

def auc(scores,targets):
    y=np.asarray(targets,dtype=int);p=y.sum();n=len(y)-p
    if not p or not n:return float('nan')
    _,inverse,counts=np.unique(scores,return_inverse=True,return_counts=True);end=np.cumsum(counts);rank=end-(counts-1)/2
    return float((rank[inverse][y==1].sum()-p*(p+1)/2)/(p*n))

def quantile(values):
    values=np.asarray(values);valid=values[np.isfinite(values)]
    return (float(np.quantile(valid,.025)),float(np.quantile(valid,.975)),len(valid)) if len(valid) else (float('nan'),float('nan'),0)

def metrics(prediction_dir,spec,replicates=1000,seed=2027,low_support=20):
    stages=spec.stage_names;frames={t:pd.read_parquet(prediction_dir/f'test_{t}.parquet') for t in stages};rows=[];cohorts={}
    introduced={name:i for i,t in enumerate(spec.stages) for name in t.introduced_classes}
    for stage,frame in frames.items():
        expected=list(spec.seen_class_indices(stage))
        if 'class_ids' in frame:
            assert all(list(ids)==expected for ids in frame.class_ids), 'Prediction class order differs from ProtocolSpec'
        assert all(len(values)==len(expected) for values in frame.logits), 'Prediction head width differs from ProtocolSpec'
    for source in spec.source_names:
        data={t:df[df.source==source].sort_values('sample_id').reset_index(drop=True) for t,df in frames.items()}
        first=data[stages[0]]
        assert not first.sample_id.duplicated().any(),'Duplicate test samples'
        for df in data.values():
            assert df.sample_id.tolist()==first.sample_id.tolist(),'Test sample set changed across stages'
            assert df.patient_id.tolist()==first.patient_id.tolist(),'Patient mapping changed'
        patient_ids,inverse=np.unique(first.patient_id.to_numpy(),return_inverse=True)
        rng=np.random.default_rng(seed);counts=rng.multinomial(len(patient_ids),np.full(len(patient_ids),1/len(patient_ids)),size=replicates)
        cohorts[source]={'samples':len(first),'patients':len(patient_ids),'same_samples_all_stages':True}
        arrays={t:(np.stack(df.logits),np.stack(df.targets),np.stack(df.valid_masks).astype(bool)) for t,df in data.items()}
        for c,name in enumerate(spec.global_classes):
            start=introduced[name];base=arrays[stages[start]]
            supported=source in spec.sources_supervising(name)
            if not supported:continue
            m=base[2][:,c];targets=base[1][m,c];pos=int(targets.sum());neg=len(targets)-pos;boots={};points={}
            for i,t in enumerate(stages):
                row={'class_id':c,'class_name':name,'source':source,'stage':t,'stage_index':i,'introduced_stage':stages[start],'introduced_index':start,'positive':pos,'negative':neg,'prevalence':pos/(pos+neg) if pos+neg else np.nan,'low_support':min(pos,neg)<low_support,'seen':i>=start,'AP':np.nan,'AUROC':np.nan,'delta_AP':np.nan,'forgetting':np.nan,'delta_CI_low':np.nan,'delta_CI_high':np.nan,'forgetting_CI_low':np.nan,'forgetting_CI_high':np.nan,'bootstrap_defined_replicates':0}
                if i<start:rows.append(row);continue
                scores,y,mask=arrays[t];assert np.array_equal(mask[:,c],m) and np.array_equal(y[m,c],targets),'Historical target/mask set changed'
                s=scores[m,c];points[i]=ap_weighted(s,targets);b=np.array([ap_weighted(s,targets,w[inverse[m]]) for w in counts]);boots[i]=b
                delta=b-boots[start];lo,hi,defined=quantile(delta)
                row.update(AP=points[i],AUROC=auc(s,targets),delta_AP=points[i]-points[start],backward_transfer=(points[i]-points[start] if i>start else np.nan),delta_CI_low=lo,delta_CI_high=hi,bootstrap_defined_replicates=defined)
                if i>start:
                    f=np.max(np.stack([boots[k] for k in range(start,i)]),axis=0)-b;lo,hi,_=quantile(f)
                    row.update(forgetting=max(points[k] for k in range(start,i))-points[i],forgetting_CI_low=lo,forgetting_CI_high=hi)
                rows.append(row)
    return pd.DataFrame(rows),cohorts
