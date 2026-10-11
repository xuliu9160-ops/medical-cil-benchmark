"""Rebuild frozen manifests from licensed baseline releases; never resample."""
import argparse,json,gzip,hashlib,shutil
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--inputs',type=Path,required=True,help='Contains benchmark_v0.1.1/manifests and benchmark_v0.2.0/manifests');p.add_argument('--work',type=Path,required=True);p.add_argument('--only',help='Optional exact recipe output path for a bounded reconstruction check');a=p.parse_args()
 import pandas as pd
 package=Path(__file__).resolve().parents[1]
 with gzip.open(package/'splits/frozen_recipes.json.gz','rt') as f:recipes=json.load(f)
 checked=set();report=[]
 for r in recipes:
  if a.only and r['output']!=a.only:continue
  src=a.inputs/r['input'];dst=a.work/r['output']
  if str(src) not in checked:
   if sha(src)!=r['input_sha256']:raise ValueError(f'Wrong frozen input: {src}; do not substitute a new split')
   checked.add(str(src))
  df=pd.read_parquet(src);assert len(df)==r['rows']
  df['global_target_vector']=df.global_target_vector.map(lambda s:''.join(s[i] for i in r['target_permutation']))
  for c,rule in r['overrides'].items():df[c]=rule['constant'] if 'constant' in rule else rule['values']
  dst.parent.mkdir(parents=True,exist_ok=True)
  if r['input_sha256']==r['original_output_sha256']:shutil.copyfile(src,dst)
  else:df.to_parquet(dst,index=False)
  h=sha(dst);report.append({'path':r['output'],'sha256':h,'historical_bytes_equal':h==r['original_output_sha256']})
 # Parquet serialization may vary by pandas/pyarrow version; bind reconstructed bytes.
 for proto in a.work.glob('*/protocols/*/protocol.json'):
  d=json.loads(proto.read_text());man=proto.parent/'manifests'
  if not man.exists() or not all((man/(n+'.parquet')).exists() for n in d['data_binding']['manifest_sha256']):continue
  for name in d['data_binding']['manifest_sha256']:d['data_binding']['manifest_sha256'][name]=sha(man/(name+'.parquet'))
  proto.write_text(json.dumps(d,indent=2))
 # D uses the ordinary4 manifests and protocol; its mapping.json remains separate.
 d=a.work/'validation/protocols/D/protocol.json'
 if d.exists():shutil.copyfile(a.work/'new_methods/protocols/ordinary4/protocol.json',d)
 (a.work/'split_rebuild.json').write_text(json.dumps({'no_resampling':True,'files':report},indent=2));print(f'Rebuilt {len(report)} manifests; no pixels read')
if __name__=='__main__':main()
