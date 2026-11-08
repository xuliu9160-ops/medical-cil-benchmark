"""Materialize portable source templates into a NEW local experiment workspace."""
import argparse,json,sys,re
from pathlib import Path

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for key in ['work','data','cache','weights','mimic','ctrate']:p.add_argument('--'+key,required=True,type=Path)
 a=p.parse_args();package=Path(__file__).resolve().parents[1];work=a.work.resolve()
 if work.exists():raise SystemExit('Refusing existing work directory; choose a new one.')
 values={k.upper():str(v.resolve()) for k,v in vars(a).items()};values.update(PACKAGE=str(package),PYTHON=sys.executable)
 if any("'" in x or '"' in x or '\n' in x or '\\' in x for x in values.values()):raise SystemExit('Use paths without quotes, newlines or backslashes.')
 sys.path.insert(0,str(package.parent/'runtime'))
 from materialize import expand_runtime,expand_templates
 expand_templates('adaptation_and_robustness',work)
 expand_runtime('adaptation_and_robustness',work)
 for f in work.rglob('*'):
  if not f.is_file():continue
  s=f.read_text()
  for k,v in values.items():s=s.replace('${'+k+'}',v)
  if re.search(r'\$\{[A-Z_]+\}',s):raise ValueError(f'Unresolved placeholder: {f}')
  f.write_text(s)
 # Explicit old-prefix maps are intentional: manifest bytes themselves are untouched.
 for f in work.rglob('configs/*.json'):
  c=json.loads(f.read_text());d=c.get('data',{})
  if 'runtime_paths' in d:
   d['runtime_paths']['prefix_map'].update({'/data/liujiax/md-mcil-cache':values['CACHE'],'/home/liujiax/md-mcil-cache':values['CACHE']})
   f.write_text(json.dumps(c,indent=2))
 for family in ['new_methods','p2l','validation']:
  for folder in ['outputs','evidence','locks']:(work/family/folder).mkdir(exist_ok=True)
 (work/'portable_paths.json').write_text(json.dumps(values,indent=2))
 print(work)
if __name__=='__main__':main()
