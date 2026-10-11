"""One final lightweight package; all private data and weights stay on server."""
from common import *
import csv,tarfile,time,shutil
from verify_package import verify

def main():
 guard_writes()
 lock=open(R/'package.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 archive=R/'midl_validation_light.tar.gz'
 if archive.exists():
  result=verify(archive)
  assert (R/'package_validation.json').exists(),'archive exists without extraction validation; manual recovery required'
  print(json.dumps(result));return
 assert (R/'outputs/C_completion.json').exists() and (R/'outputs/B_completion.json').exists(),'final outputs not ready'
 while True:
  state=read(P/'independent_runs/coordination_20260919/state.json')
  active=[k for k,v in state['jobs'].items() if ('finaliz' in k.lower() or 'pack' in k.lower()) and v.get('status','').upper()=='RUNNING']
  # Also recognize actual original compression/finalization processes.
  procs=subprocess.check_output(['ps','-eo','pid,args'],text=True).splitlines()
  heavy=[line for line in procs if str(P) in line and str(R) not in line and any(x in line.lower() for x in ['finaliz','tar -','tar.gz','zip -'])]
  if not active and not heavy:break
  write(R/'package_status.json',{'status':'WAITING_RESOURCE','reason':'original finalizer/compressor I/O priority','utc':utc()});time.sleep(30)
 write(R/'package_status.json',{'status':'RUNNING','utc':utc()})
 private=[]
 for p in sorted((R/'private').rglob('*')):
  if p.is_file() and not p.is_symlink():private.append({'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':sha(p)})
 write(R/'private_asset_index.json',{'contents_exported':False,'files':private})
 roots=['REPORT.md','completion.json','run_index.json','asset_catalog.json','asset_catalog.csv','asset_catalog_with_state.json','evaluation_plan.json','evaluation_plan.sha256','training_freeze.json','training_freeze.sha256','USER_REQUEST.md','USER_REQUEST.sha256','authorization.json','environment_fingerprint.json','reference_adoption_map.json','development_gate.json','development_gate.sha256','development_gate_inputs.json','development_gate_inputs.sha256','test_entry.json','COMMANDS.sh','private_asset_index.json']
 paths={R/n for n in roots if (R/n).is_file()}
 for directory in ['scripts','configs','outputs','evidence']:
  for p in (R/directory).rglob('*'):
   if p.is_file() and p.suffix in {'.py','.json','.csv','.png','.svg','.sha256','.md'} and '.partial' not in p.name and 'private' not in p.name.lower():paths.add(p)
 paths.update(p for p in (R/'code/formal/src').rglob('*.py') if p.is_file())
 for name in ['code/formal/pyproject.toml','logs/events.jsonl','logs/resources.jsonl']:
  if (R/name).is_file():paths.add(R/name)
 stage=R/'package_staging';stage.mkdir(exist_ok=True)
 rows=[]
 for p in sorted(paths):
  assert not p.is_symlink() and p.resolve().is_relative_to(R)
  assert p.stat().st_size<50*1024*1024,('unexpected large public file',str(p))
  rel=p.relative_to(R);target=stage/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,target)
  rows.append({'path':str(rel),'bytes':target.stat().st_size,'sha256':sha(target)})
 manifest=stage/'FILE_MANIFEST.csv'
 with manifest.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=['path','bytes','sha256']);w.writeheader();w.writerows(rows)
 temp=R/'midl_validation_light.tar.gz.partial'
 with tarfile.open(temp,'w:gz',compresslevel=6) as t:
  for q in rows:t.add(stage/q['path'],arcname=q['path'],recursive=False)
  t.add(manifest,arcname='FILE_MANIFEST.csv',recursive=False)
 os.replace(temp,archive)
 Path(str(archive)+'.sha256').write_text(sha(archive)+'  '+archive.name+'\n')
 result=verify(archive)
 extracted=R/'tmp/package_verification';extracted.mkdir(exist_ok=True)
 # verify() has rejected links, traversal, duplicate and unlisted members.
 with tarfile.open(archive,'r:gz') as t:
  for m in t.getmembers():
   dst=extracted/m.name;dst.parent.mkdir(parents=True,exist_ok=True)
   with t.extractfile(m) as source,dst.open('wb') as out:shutil.copyfileobj(source,out)
 for q in rows:
  p=extracted/q['path'];assert p.stat().st_size==int(q['bytes']) and sha(p)==q['sha256']
 result.update({'extraction_verified':True,'extraction_directory':str(extracted),'utc':utc()})
 write(R/'package_validation.json',result);write(R/'package_status.json',{'status':'COMPLETE',**result});print(json.dumps(result))
if __name__=='__main__':main()
