"""CPU-only source metrics and patient-paired bootstrap from saved raw logits."""
import argparse,csv,json,hashlib,functools,collections
from pathlib import Path
import numpy as np
import pandas as pd

SHARED=[0,1,6,10,14]
def writecsv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        keys=list(dict.fromkeys(k for r in rows for k in r));w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
def finite(x):return float(x) if np.isfinite(x) else None
def weighted_metrics(scores,targets,weights):
    """Ties grouped, both signs required, exactly the formal per-class definitions."""
    order=np.argsort(-scores,kind='stable');s=scores[order];y=targets[order];w=weights[:,order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    if not len(s):return np.full((len(weights),2),np.nan)
    tp=np.cumsum(w*y[None,:],axis=1)[:,ends];fp=np.cumsum(w*(1-y)[None,:],axis=1)[:,ends]
    dp=np.diff(tp,axis=1,prepend=0);dn=np.diff(fp,axis=1,prepend=0);P=tp[:,-1];N=fp[:,-1]
    prec=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
    ap=np.divide((dp*prec).sum(1),P,out=np.full(len(P),np.nan),where=P>0)
    auc=np.divide(((dn*(tp+np.pad(tp[:,:-1],((0,0),(1,0)))))*.5).sum(1),P*N,out=np.full(len(P),np.nan),where=P*N>0)
    ap[(P==0)|(N==0)]=np.nan;return np.stack([ap,auc],axis=1)

class Evaluator:
    def __init__(self,study):
        self.study=study;self.root=study.parents[1];self.runs={};self.bootstrap_cache={};self.weights={};self.counts=[];self.support=[];self.cohorts=[];self.missing=[]
        for i in range(4):self.runs['M'+str(i)]=self.root/'independent_runs/mas_mechanism_20260919/runs'/('M'+str(i))
        self.runs.update({'historical_MAS':self.root/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_mas','historical_LwF':self.root/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_lwf','RebLL':self.root/'independent_runs/new_baselines_20260919/runs/additional_four_rebll_20260919_r1'})
        for v in ['C0','C1','C2','C3','S-CXR','S-CT','S-Both']:
            if (study/'runs'/v/'verification.json').exists() and json.loads((study/'runs'/v/'verification.json').read_text()).get('status')=='COMPLETED':self.runs[v]=study/'runs'/v
        self.protocol=json.load(open(self.root/'data/benchmark_v0.2.0/protocol.json'));self.classes=self.protocol['global_classes'];self.intro={self.classes.index(c):s['name'] for s in self.protocol['stages'] for c in s['introduced_classes']}
    @functools.lru_cache(maxsize=100)
    def frame(self,run,stage,source,split='test'):
        path=self.runs[run]/'predictions'/f'{split}_{stage}.parquet'
        if run.startswith('S-') and stage!='T3':path=self.runs['M0']/'predictions'/f'{split}_{stage}.parquet'
        df=pd.read_parquet(path);df=df[df.source==source].sort_values('sample_id');assert df.sample_id.is_unique
        return df,path
    def cell(self,run,stage,source,cid,split='test'):
        df,path=self.frame(run,stage,source,split);ids=df.sample_id.astype(str).to_numpy();patients=df.patient_id.astype(str).to_numpy();classes=list(df.class_ids.iloc[0]);idx=classes.index(cid)
        mask=np.stack(df.valid_masks.to_numpy())[:,idx].astype(bool);y=np.stack(df.targets.to_numpy())[:,idx];z=np.stack(df.logits.to_numpy())[:,idx]
        return ids,patients,mask,y,z,path
    def draws(self,source,patients):
        uniq=np.unique(patients);fingerprint=hashlib.sha256('\n'.join(uniq).encode()).hexdigest();key=(source,fingerprint)
        if key not in self.weights:
            seed=int.from_bytes(hashlib.sha256(('20270923:'+source).encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
            self.weights[key]=(uniq,rng.multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=1000).astype(np.float64))
        uniq,w=self.weights[key];return w[:,np.searchsorted(uniq,patients)]
    def metric(self,run,stage,source,cid,bootstrap=False):
        key=(run,stage,source,cid)
        if bootstrap and key in self.bootstrap_cache:return self.bootstrap_cache[key]
        ids,pts,m,y,z,path=self.cell(*key)
        if bootstrap:weight=self.draws(source,pts)[:,m]
        else:weight=np.ones((1,int(m.sum())))
        result=weighted_metrics(z[m],y[m],weight)
        if bootstrap:self.bootstrap_cache[key]=result
        return result
    def aligned(self,keys):
        base=self.cell(*keys[0])
        for key in keys[1:]:
            cur=self.cell(*key)
            for i in range(4):
                if not np.array_equal(base[i],cur[i]):raise ValueError('cohort/patient/mask/label mismatch '+str(keys))
    def collect(self):
        for run,rr in self.runs.items():
            stages=['T3'] if run.startswith('S-') else ['T0','T1','T2','T3']
            for stage in stages:
                for split in ['test','dev']:
                    path=rr/'metrics'/f'{split}_{stage}_per_class.json'
                    if not path.exists():self.missing.append({'run':run,'stage':stage,'split':split,'path':str(path)});continue
                    ds=json.load(open(path))
                    for d in ds:
                        cid=d['class_id'];source=d['source'];n=d['positive']+d['negative'];npats=None;cohort_hash='';constAP=None
                        if n:
                            ids,pts,m,y,z,pred=self.cell(run,stage,source,cid,split);assert int(m.sum())==n;assert int(y[m].sum())==d['positive'];npats=len(np.unique(pts[m]));cohort_hash=hashlib.sha256(json.dumps(sorted(zip(ids[m].tolist(),pts[m].tolist(),y[m].tolist())),separators=(',',':')).encode()).hexdigest();constAP=d['positive']/n
                        self.support.append({'run_id':run,'stage':stage,'split':split,'source':source,'class_id':cid,'disease':self.classes[cid],'introduction_stage':self.intro[cid],'AP':d['AP'],'AUROC':d['AUROC'],'positive':d['positive'],'negative':d['negative'],'valid':n,'patients':npats,'constant_score_AP':constAP,'cohort_label_patient_sha256':cohort_hash,'origin':'existing_evaluation_plus_CPU_patient_support','source_file':str(path)})
                        if split=='test' and n:
                            calc=self.metric(run,stage,source,cid)[0]
                            for j,k in enumerate(['AP','AUROC']):
                                if d[k] is not None and abs(calc[j]-d[k])>1e-10:raise ValueError('metric reconstruction mismatch')
            print('evaluated',run,flush=True)
        rows=[]
        for run in self.runs:
            for stage in (['T3'] if run.startswith('S-') else ['T0','T1','T2','T3']):
                for split in ['test','dev']:
                    subset=[r for r in self.support if r['run_id']==run and r['stage']==stage and r['split']==split]
                    r={'run_id':run,'stage':stage,'split':split}
                    for metric in ['AP','AUROC']:
                        byclass={c:np.mean([x[metric] for x in subset if x['class_id']==c and x[metric] is not None]) for c in {x['class_id'] for x in subset} if any(x['class_id']==c and x[metric] is not None for x in subset)}
                        for part,cs in [('cumulative',list(byclass)),('old',[c for c in byclass if self.intro[c]!=stage]),('new',[c for c in byclass if self.intro[c]==stage])]:r[part+'_'+metric]=float(np.mean([byclass[c] for c in cs])) if cs else None
                    raw=self.runs[run]/'metrics'/f'{split}_{stage}_summary.json'
                    if raw.exists():d=json.load(open(raw));r['original_signed_F']=d.get('average_forgetting',d.get('forgetting',{}).get('average_forgetting') if isinstance(d.get('forgetting'),dict) else None);r['original_summary_file']=str(raw)
                    prior=[]
                    for oldstage in ['T0','T1','T2'][:int(stage[1:])]:
                        initial=self.runs['M0' if run.startswith('S-') else run]/'metrics'/f'{split}_{oldstage}_summary.json'
                        if initial.exists() and raw.exists():
                            born={x['class_index']:x['average_precision'] for x in json.loads(initial.read_text())['per_class'] if self.intro[x['class_index']]==oldstage}
                            diff=[x['average_precision']-born[x['class_index']] for x in d['per_class'] if x['class_index'] in born and x['average_precision'] is not None and born[x['class_index']] is not None]
                            if diff:prior.append(float(np.mean(diff)))
                    r['original_stage_mean_BWT']=float(np.mean(prior)) if prior else None
                    rows.append(r)
        writecsv(self.study/'analysis/evaluation_by_source.csv',self.support);writecsv(self.study/'analysis/stage_summary.csv',rows)
        ret=[]
        for run in self.runs:
            for c in SHARED:
                first='T2' if run.startswith('S-') else self.intro[c]
                if self.intro[c]=='T3':first='T3'
                for source in ['native_2d','native_3d']:
                    for metric in ['AP','AUROC']:
                        end=next((r for r in self.support if r['run_id']==run and r['stage']=='T3' and r['split']=='test' and r['source']==source and r['class_id']==c),None)
                        if not end:continue
                        if run.startswith('S-') and first!='T3':begin=next(r for r in self.support if r['run_id']=='M0' and r['stage']=='T2' and r['split']=='test' and r['source']==source and r['class_id']==c)
                        else:begin=next(r for r in self.support if r['run_id']==run and r['stage']==first and r['split']=='test' and r['source']==source and r['class_id']==c)
                        ret.append({'run_id':run,'source':source,'disease':self.classes[c],'metric':metric,'baseline_stage':first,'first_or_boundary_value':begin[metric],'final_value':end[metric],'change':end[metric]-begin[metric] if first!='T3' and end[metric] is not None and begin[metric] is not None else None,'interpretation':'learning_only' if first=='T3' else 'boundary_change' if run.startswith('S-') else 'retention_from_first','valid':end['valid'],'patients':end['patients']})
        writecsv(self.study/'analysis/shared_retention.csv',ret);return rows
    def bootstrap(self):
        pairs=[('M1','M0'),('M2','M0'),('M3','M0')]+[(v,'C0') for v in ['C1','C2','C3'] if v in self.runs]+[(x,y) for x,y in [('S-CT','S-CXR'),('S-Both','S-CXR'),('S-Both','S-CT')] if x in self.runs and y in self.runs];out=[]
        for method,ref in pairs:
            for source in ['native_2d','native_3d']:
                for c in SHARED[:-1]:
                    first='T2' if method.startswith('S-') else self.intro[c];keys=[(method,'T3',source,c),(ref,'T3',source,c),(method,first,source,c),(ref,first,source,c)];self.aligned(keys)
                    values=[self.metric(*k,bootstrap=True) for k in keys];point=[self.metric(*k)[0] for k in keys]
                    for contrast,idx in [('final_difference',[1,-1,0,0]),('retention_difference',[1,-1,-1,1]),('method_change',[1,0,-1,0]),('reference_change',[0,1,0,-1])]:
                        for j,metric in enumerate(['AP','AUROC']):
                            arr=sum(sign*v[:,j] for sign,v in zip(idx,values) if sign);pt=sum(sign*v[j] for sign,v in zip(idx,point) if sign);ok=np.isfinite(arr);lo,hi=np.quantile(arr[ok],[.025,.975]) if ok.any() else (np.nan,np.nan)
                            out.append({'method':method,'reference':ref,'source':source,'disease':self.classes[c],'baseline_stage':first,'metric':metric,'contrast':contrast,'estimate':finite(pt),'CI95_low':finite(lo),'CI95_high':finite(hi),'resamples':1000,'undefined_resamples':int((~ok).sum()),'unit':'0-1; multiply by100 for percentage points','resampling':'paired patient clusters within source; reused across methods/checkpoints','training_seed_uncertainty':False})
            # Global final macro: same per-source patient draws reused across all diseases.
            arrays=[];points=[]
            for c in range(18):
                parts=[];pts=[]
                for source in ['native_2d','native_3d'] if c in SHARED else ['native_3d']:
                    keys=[(method,'T3',source,c),(ref,'T3',source,c)];self.aligned(keys);parts.append(self.metric(*keys[0],bootstrap=True)-self.metric(*keys[1],bootstrap=True));pts.append(self.metric(*keys[0])[0]-self.metric(*keys[1])[0])
                arrays.append(np.nanmean(parts,axis=0));points.append(np.nanmean(pts,axis=0))
            ar=np.nanmean(arrays,axis=0);pt=np.nanmean(points,axis=0)
            for j,k in enumerate(['AP','AUROC']):
                ok=np.isfinite(ar[:,j]);lo,hi=np.quantile(ar[ok,j],[.025,.975]) if ok.any() else (np.nan,np.nan);out.append({'method':method,'reference':ref,'source':'hierarchical_macro','disease':'all_18','baseline_stage':'','metric':k,'contrast':'final_difference','estimate':finite(pt[j]),'CI95_low':finite(lo),'CI95_high':finite(hi),'resamples':1000,'undefined_resamples':int((~ok).sum()),'unit':'0-1; multiply by100 for percentage points','resampling':'independent source patient draws; sources then disease macro; undefined cells excluded per formal aggregation','training_seed_uncertainty':False})
            print('bootstrap',method,ref,flush=True)
        writecsv(self.study/'analysis/paired_patient_bootstrap.csv',out)
    def run(self):
        rows=self.collect();self.bootstrap();(self.study/'analysis/evaluation_status.json').write_text(json.dumps({'status':'COMPLETED','runs':list(self.runs),'stage_rows':len(rows),'missing':self.missing,'bootstrap_resamples':1000,'GPU_inference':False},indent=2))

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',required=True,type=Path);a=p.parse_args();Evaluator(a.study.resolve()).run()
if __name__=='__main__':main()
