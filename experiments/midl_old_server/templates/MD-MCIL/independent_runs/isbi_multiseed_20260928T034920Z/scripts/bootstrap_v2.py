"""Only six CXR Cardiomegaly final-AUROC paired patient contrasts; CPU only."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import sys,json,hashlib,importlib.util,argparse,fcntl,csv
from pathlib import Path
import numpy as np
import pandas as pd
from runtime import B,R,read,write,sha
V=B/'revisions/isbi_v2_20261003';OUT=B/'derived/bootstrap_v2';OUT.mkdir(parents=True,exist_ok=True)
HIST=R/'code/mas-round3-snapshot-20260923/scripts/mas_round2/evaluate.py'
spec=importlib.util.spec_from_file_location('historical_weighted_metrics',HIST);old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
COLS=['method','reference','protocol','seed','source','disease','baseline_stage','metric','contrast','estimate','CI95_low','CI95_high','resamples','undefined_resamples','units','resampling']
def definitions():
 return [{'seed':s,'tag':t,'lambda':l,'run_id':f'isbi_four_U_mas_lambda_{t}_all_s{s}','reference_run_id':'formal_v020_4stage_s2027_20260912_r1_mas' if s==2027 else f'isbi_four_U_mas_all_s{s}'} for s in [2027,2028,2029] for l,t in [(0.25,'0p25'),(0.5,'0p5')]]
def base(x):return {'method':f"MAS (lambda={x['lambda']})",'reference':'MAS','protocol':'four','seed':x['seed'],'source':'native_2d','disease':'Cardiomegaly','baseline_stage':'T0','metric':'AUROC','contrast':'final_difference','estimate':None,'CI95_low':None,'CI95_high':None,'resamples':1000,'undefined_resamples':None,'units':'0-1; x100 = pp','resampling':'patient clusters, identical weights methods/checkpoints, independent sources; no pooled training seeds','status':'PENDING','reason':'final predictions not yet complete',**x}
def collect():
 rows=[]
 for x in definitions():
  p=OUT/f"s{x['seed']}_{x['tag']}.json";rows.append(read(p) if p.exists() else base(x))
 fields=COLS+list(dict.fromkeys(k for r in rows for k in r if k not in COLS))
 with (B/'bootstrap_v2.lock').open('a+') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  target=B/'derived/paired_patient_bootstrap.csv';tmp=target.with_suffix('.tmp')
  with tmp.open('w') as f:
   w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:'NA' if v is None else v for k,v in r.items()} for r in rows)
  os.replace(tmp,target)
 return rows

def run_pair(x):
 protocol=read(R/'data/benchmark_v0.2.0/protocol.json');cid=protocol['global_classes'].index('Cardiomegaly');roots=[B/'runs'/x['run_id'],(R/'experiments/formal'/x['reference_run_id'] if x['seed']==2027 else B/'runs'/x['reference_run_id'])]
 frames=[];inputs=[]
 for root in roots:
  p=root/'predictions/test_T3.parquet';assert p.exists(),f'missing fixed T3 prediction: {p}'
  df=pd.read_parquet(p);df=df[df.source=='native_2d'].sort_values('sample_id');assert df.sample_id.is_unique and df.patient_id.notna().all();assert len(df)>0
  assert all(cid in list(a) for a in df.class_ids);ids=df.sample_id.astype(str).to_numpy();pts=df.patient_id.astype(str).to_numpy();classes=list(df.class_ids.iloc[0]);assert all(list(a)==classes for a in df.class_ids);ix=classes.index(cid)
  mask=np.stack(df.valid_masks.to_numpy())[:,ix].astype(bool);y=np.stack(df.targets.to_numpy())[:,ix];z=np.stack(df.logits.to_numpy())[:,ix];assert np.isfinite(z[mask]).all();frames.append((ids,pts,mask,y,z));inputs.append({'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p)})
 for i in range(4):assert np.array_equal(frames[0][i],frames[1][i]),'full cohort/patient/mask/target mismatch; no intersection allowed'
 ids,pts,mask,y,z=frames[0]
 # Frozen manifest verifies that BOTH prediction tables cover the intended full source cohort.
 manifest=R/'data/benchmark_v0.2.0/manifests/mimic_silver_test.parquet';mf=pd.read_parquet(manifest)
 assert sha(manifest)==protocol['data_binding']['manifest_sha256']['mimic_silver_test']
 sys.path.insert(0,str(R/'code/four-stage/src'))
 from remcil.data.manifest_dataset import rows_from_records
 from remcil.data.labels import encode_evaluation_labels
 from remcil.protocol import ProtocolSpec
 from remcil.evaluation.artifacts import anonymous_id
 ps=ProtocolSpec.from_dict(protocol)
 rows=sorted(rows_from_records(mf.to_dict('records'),ps.global_classes),key=lambda r:anonymous_id('native_2d',r.sample_key))
 assert np.array_equal(ids,np.array([anonymous_id('native_2d',r.sample_key) for r in rows])), 'frozen manifest cohort differs'
 assert np.array_equal(pts,np.array([anonymous_id('native_2d',r.patient_id) for r in rows])), 'frozen patient mapping differs'
 labels=[encode_evaluation_labels(ps,'T3','native_2d',r.observations) for r in rows]
 assert np.array_equal(mask,np.array([bool(x.valid_label_mask[cid]) for x in labels])), 'frozen evaluation mask differs'
 assert np.array_equal(y,np.array([float(x.target[cid]) for x in labels])), 'frozen labels differ'
 inputs.append({'path':str(manifest),'bytes':manifest.stat().st_size,'sha256':sha(manifest)})
 uniq=np.unique(pts);tag=f"four:{x['seed']}:native_2d";rng_seed=int.from_bytes(hashlib.sha256(('20270925:'+tag).encode()).digest()[:8],'little');rng=np.random.default_rng(rng_seed)
 # Same single multinomial call and shape as historical draws(). No replacement for undefined draws.
 weights=rng.multinomial(len(uniq),np.full(len(uniq),1/len(uniq)),size=1000).astype(np.float64);indices=np.searchsorted(uniq,pts)[mask];values=[];points=[]
 for fr in frames:
  scores=fr[4][mask];values.append(np.concatenate([old.weighted_metrics(scores,y[mask],w[:,indices])[:,1] for w in np.array_split(weights,20)]));points.append(float(old.weighted_metrics(scores,y[mask],np.ones((1,int(mask.sum()))))[0,1]))
 diff=values[0]-values[1];valid=np.isfinite(diff);low,high=np.quantile(diff[valid],[.025,.975]) if valid.any() else (np.nan,np.nan)
 for root,point in zip(roots,points):
  metric=next(d for d in read(root/'metrics/test_T3_per_class.json') if d['source']=='native_2d' and d['class_name']=='Cardiomegaly');assert abs(metric['AUROC']-point)<1e-10;assert metric['positive']==int(y[mask].sum()) and metric['negative']==int(mask.sum()-y[mask].sum())
 def finite(v):return float(v) if np.isfinite(v) else None
 row={**base(x),'status':'COMPLETED','reason':'','estimate':finite(points[0]-points[1]),'CI95_low':finite(low),'CI95_high':finite(high),'undefined_resamples':int((~valid).sum()),'valid_resamples':int(valid.sum()),'method_AUROC':points[0],'reference_AUROC':points[1],'patients':len(uniq),'valid_patients':len(np.unique(pts[mask])),'positive':int(y[mask].sum()),'negative':int(mask.sum()-y[mask].sum()),'bootstrap_rng_seed':rng_seed,'rng_derivation':"int.from_bytes(SHA256('20270925:four:<seed>:native_2d')[:8], 'little')","quantile":"numpy.quantile([0.025,0.975], default linear)",'input_assets':json.dumps(inputs),'historical_algorithm':str(HIST),'historical_algorithm_sha256':sha(HIST),'cohort_label_patient_sha256':hashlib.sha256(json.dumps(list(zip(ids.tolist(),pts.tolist(),mask.tolist(),y.tolist())),separators=(',',':')).encode()).hexdigest()}
 write(OUT/f"s{x['seed']}_{x['tag']}.json",row);collect();write(OUT/f"s{x['seed']}_{x['tag']}_verification.json",{'status':'COMPLETED','pair':x,'attempted_resamples':1000,'valid':int(valid.sum()),'undefined':int((~valid).sum()),'resource':'CPU only','gpu_used':False})

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int);p.add_argument('--tag');p.add_argument('--collect',action='store_true');a=p.parse_args()
 if a.collect:collect()
 else:
  x=next(d for d in definitions() if d['seed']==a.seed and d['tag']==a.tag)
  try:run_pair(x)
  except Exception as e:
   write(OUT/f"s{x['seed']}_{x['tag']}.json",{**base(x),'status':'BLOCKED','reason':str(e)});collect();raise
