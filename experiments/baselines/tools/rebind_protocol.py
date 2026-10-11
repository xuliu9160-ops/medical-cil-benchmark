#!/usr/bin/env python3
"""Bind a NEW local protocol to reconstructed Parquet bytes; scientific fields unchanged."""
import argparse,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--protocol',type=Path,required=True);p.add_argument('--manifests',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise SystemExit('Refusing overwrite')
d=json.loads(a.protocol.read_text())
for name in d['data_binding']['manifest_sha256']:
 f=a.manifests/(name+'.parquet')
 if not f.is_file():raise SystemExit('Missing '+str(f))
 d['data_binding']['manifest_sha256'][name]=hashlib.sha256(f.read_bytes()).hexdigest()
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(d,indent=2)+'\n');print(a.output)
