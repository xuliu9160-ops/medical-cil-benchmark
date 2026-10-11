"""CPU-only syntax, JSON, configuration and import checks; no models/data loaded."""
import argparse,ast,json,os,subprocess,sys
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--work',type=Path);a=p.parse_args();package=Path(__file__).resolve().parents[1]
 py=list(package.rglob('*.py'));js=list(package.rglob('*.json'))
 for f in py:ast.parse(f.read_text(),filename=str(f))
 for f in js:json.loads(f.read_text())
 if a.work:
  for family,entry in [('new_methods','runtime'),('p2l','runtime'),('validation','worker')]:
   root=(a.work/family).resolve()
   code='''import sys,pathlib,json
sys.path.insert(0,sys.argv[1]);import common
import importlib;importlib.import_module(sys.argv[2])
root=pathlib.Path(sys.argv[1]).parent
for f in sorted((root/'configs').glob('*.json')):
 p=common.plan(f.stem)
 assert pathlib.Path(p.protocol_path).exists()
print(root.name, 'configuration/import OK', len(list((root/'configs').glob('*.json'))))
'''
   subprocess.run([sys.executable,'-B','-c',code,str(root/'scripts'),entry],env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1'),check=True)
 print(f'Syntax OK: {len(py)} Python; JSON OK: {len(js)}; no model construction, data iteration or CUDA checks')
if __name__=='__main__':main()
