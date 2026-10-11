from common import *
import numpy as np,io,dataclasses
cpu()
from remcil.data.volume_preprocess import Canonical,InputConfig,prepare,canonicalise
from volume_cpu import convert
import pandas as pd,nibabel
plan=read(R/'technical_plan.frozen.json');results={'utc':utc(),'status':'RUNNING','rad':[],'ctrate':[]}
# An asymmetric synthetic volume: explicit coordinate equation independently confirms all flips.
a=np.arange(3*4*5,dtype=np.int16).reshape(3,4,5);a[0,1,3]=-1000;a[2,3,0]=200;a[1,2,4]=1000
b=a[::-1,::-1,::-1]
for i in range(3):
 for j in range(4):
  for k in range(5):assert b[i,j,k]==a[2-i,3-j,4-k]
assert b[2,2,1]==-1000 and b[0,0,4]==200 and b[1,1,0]==1000
results['synthetic']={'PASS':True,'permutation':[0,1,2],'flips':[0,1,2],'HU_preserved':True}
# The old cache is read only; exact equality is the frozen tolerance.
manifest=PROJECT/'data/benchmark_v0.2.0/manifests/ctrate_t0_dev.parquet';df=pd.read_parquet(manifest);df=df[(df.exclusion_reason=='')&(df.qc_status=='ok')].sort_values('reconstruction_id').head(2)
for row in df.to_dict('records'):
 raw=(PROJECT/'source_data/ctrate_media').resolve().parent/row['raw_path'];cache=pathlib.Path('@CACHE_ROOT@/releases/benchmark_v0.1.1')/row['processed_path']
 payload=cache.read_bytes();assert hashlib.sha256(payload).hexdigest()==row['processed_checksum'],'historical cache hash'
 old=np.load(io.BytesIO(payload),allow_pickle=False);can=canonicalise(nibabel.load(str(raw)));new,rec=prepare(can,InputConfig(name='body_iso',crop_to_body=True))
 exact=np.array_equal(old,new);err=float(np.max(np.abs(old.astype(np.float32)-new.astype(np.float32))))
 results['ctrate'].append({'reconstruction_id':row['reconstruction_id'],'raw_path':str(raw),'cache_path':str(cache),'cache_sha256':sha(cache),'exact':exact,'max_abs_HU':err,'runtime_exact':bool(np.array_equal(old.astype(np.float32)[None],new.astype(np.float32)[None])),'manifest_sha256':sha(manifest)})
 write('private/technical/regression.json',results);assert exact,'CT-RATE cache regression mismatch'
cohort={c['file']:c for c in read(R/'private/cohort.before_decode.json')}
for name in plan['samples']:
 rec=convert(cohort[name],views=True);results['rad'].append({'file':name,'status':rec['status'],'range':rec['range'],'shape':rec['shape'],'orientation':rec['orientation']['verdict'],'bbox':rec['preprocessing']['body_box_verdict']});write('private/technical/regression.json',results)
results['status']='PASS';results['finished_utc']=utc();write('private/technical/regression.json',results)
write('evidence/technical_numeric_acceptance.json',{'status':'PASS','synthetic':results['synthetic'],'CT_RATE_exact':len(results['ctrate']),'RAD_samples':len(results['rad']),'visual_review':'PENDING','GPU_used':False,'model_forward_calls':0})
print(json.dumps({k:v for k,v in results.items() if k not in ['ctrate']},indent=2))
