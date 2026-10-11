#!/usr/bin/env python3
"""Recover original fold assignments by joining authorized patient IDs; no RNG."""
import argparse,csv,gzip,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--recipe',type=Path,required=True);p.add_argument('--source',choices=['native_2d','native_3d'],required=True);p.add_argument('--patients-csv',type=Path,required=True);p.add_argument('--id-column',required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
if a.output.exists():raise SystemExit('Refusing overwrite')
lookup={}
with a.patients_csv.open() as h:
 for r in csv.DictReader(h):
  pid=r[a.id_column];key=hashlib.sha256(('MDMCIL-patient-membership-v1|'+a.source+'|'+pid).encode()).hexdigest();lookup[key]=pid
with gzip.open(a.recipe,'rt') as h:rows=list(csv.DictReader(h))
result=[]
for r in rows:
 key=r.pop('patient_key')
 if key not in lookup:raise SystemExit('Missing licensed patient identifier for key '+key)
 result.append({a.id_column:lookup[key],**r})
a.output.parent.mkdir(parents=True,exist_ok=True)
with a.output.open('w') as h:w=csv.DictWriter(h,fieldnames=list(result[0]));w.writeheader();w.writerows(result)
print('Rebuilt',len(result),'unchanged patient assignments')
