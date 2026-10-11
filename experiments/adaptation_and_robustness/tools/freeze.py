"""Seal portable inputs before starting runs; outputs are excluded."""
import argparse,json,hashlib
from pathlib import Path

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path,required=True);p.add_argument('--family',action='append',choices=['new_methods','p2l','validation']);a=p.parse_args()
 for family in (a.family or ['new_methods','p2l','validation']):
  root=a.work/family
  if list((root/'outputs').glob('*/checkpoints/*.pt')):raise SystemExit(f'{family}: finished runs exist; do not change their freeze')
  files={str(f.relative_to(root)):sha(f) for f in sorted(root.rglob('*')) if f.is_file() and f.suffix in ['.py','.json','.parquet'] and not any(x in f.relative_to(root).parts for x in ['outputs','evidence','locks','__pycache__']) and f.name not in ['freeze.json']}
  f=root/'freeze.json';f.write_text(json.dumps({'scope':'portable code export; not the historical experiment freeze','files':files},indent=2));(root/'freeze.sha256').write_text(sha(f)+'  freeze.json\n')
 print('Portable freezes written. Repeat only before ANY training, after installing data/binding encoders.')
if __name__=='__main__':main()
