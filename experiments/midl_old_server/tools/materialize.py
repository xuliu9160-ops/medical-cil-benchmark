#!/usr/bin/env python3
"""Render portable source/config templates into a NEW workspace; no jobs run."""
import argparse,json,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--config',required=True,type=Path);p.add_argument('--output',required=True,type=Path);a=p.parse_args()
root=Path(__file__).resolve().parents[1];out=a.output.resolve()
if out.exists():raise SystemExit('Output must not already exist; refusing overwrite')
cfg=json.loads(a.config.read_text());cfg['WORKSPACE']=str(out)
for k,v in cfg.items():
 if not isinstance(v,str) or '\n' in v or "'" in v or '"' in v or '\\' in v:raise SystemExit('Use simple POSIX paths/values: '+k)
import re
out.mkdir(parents=True)
for src in (root/'templates').rglob('*'):
 if not src.is_file():continue
 text=src.read_text()
 for k,v in cfg.items():text=text.replace('@'+k+'@',v)
 unresolved=re.findall(r'@[A-Z][A-Z0-9_]+@',text)
 if unresolved:raise SystemExit(str(src)+': unresolved '+repr(unresolved))
 dst=out/src.relative_to(root/'templates');dst.parent.mkdir(parents=True,exist_ok=True);dst.write_text(text)
links={'MD-MCIL/source_data/mimic_cxr_jpg_2.1.0':'MIMIC_ROOT','MD-MCIL/source_data/ctrate_media':'CT_ROOT','MD-MCIL/source_data/ctrate_metadata':'CT_METADATA_ROOT','MD-MCIL/data/CheXpert':'CHEXPERT_ROOT','MD-MCIL/data/RAD-ChestCT/raw':'RAD_ROOT'}
for rel,key in links.items():
 dst=out/rel;dst.parent.mkdir(parents=True,exist_ok=True)
 if not dst.exists():dst.symlink_to(cfg[key],target_is_directory=True)
py=out/'MD-MCIL/environment/venv/bin/python';py.parent.mkdir(parents=True,exist_ok=True);py.symlink_to(cfg['PYTHON'])
print(out)
