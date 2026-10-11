#!/usr/bin/env python3
"""Replay frozen ordered membership, stages, masks and exclusions; never resample.
Inputs are authorized candidate manifests with labels in --source-protocol order.
The packaged recipe has no patient identities or target labels.
"""
import argparse,gzip,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--recipe',type=Path,required=True);p.add_argument('--candidates',type=Path,nargs='+',required=True);p.add_argument('--source-protocol',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
import pyarrow as pa
import pyarrow.parquet as pq
if a.output.exists():raise SystemExit('refusing overwrite')
with gzip.open(a.recipe,'rt') as f:header=json.loads(next(f));wanted=[json.loads(line) for line in f]
profiles=json.loads(a.recipe.with_name(a.recipe.name.replace('.jsonl.gz','.profiles.json')).read_text())
source=json.loads(a.source_protocol.read_text())['global_classes'];target=header['target_class_names'];perm=[source.index(c) for c in target]
def key(r):return hashlib.sha256(json.dumps([r.get(k,'') for k in header['key_fields']],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
need={x[0] for x in wanted};found={}
for path in a.candidates:
 files=sorted(path.glob('*.parquet')) if path.is_dir() else [path]
 for f in files:
  for r in pq.read_table(f).to_pylist():
   k=key(r)
   if k not in need:continue
   labels=''.join(r['global_target_vector'][i] for i in perm)
   # Prefer no arbitrary candidate when label versions conflict.
   digest=hashlib.sha256(labels.encode()).hexdigest()
   
   if k in found and found[k]['global_target_vector'] != labels:raise SystemExit('Conflicting label versions for '+k)
   found[k]=dict(r,global_target_vector=labels)
rows=[]
for k,profile in wanted:
 if k not in found:raise SystemExit('Missing candidate or wrong label version: '+k+'; do not randomize or impute')
 r=found[k].copy();r.update(profiles[profile]);rows.append({c:r.get(c,'') for c in header['columns']})
digest=hashlib.sha256(''.join(hashlib.sha256(r['global_target_vector'].encode()).hexdigest() for r in rows).encode()).hexdigest()
if digest!=header['ordered_labels_digest']:raise SystemExit('Label version mismatch; no output written')
a.output.parent.mkdir(parents=True,exist_ok=True);pq.write_table(pa.Table.from_pylist(rows),a.output)
print(json.dumps({'rows':len(rows),'output':str(a.output),'membership_masks_exclusions':'replayed exactly','parquet_byte_identity':'not claimed; rebind local protocol manifest SHA after validation'}))
