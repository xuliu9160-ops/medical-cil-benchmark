#!/usr/bin/env python3
"""Package an explicit safe allowlist; actually unpack and verify under R only."""
from pathlib import Path,PurePosixPath
import hashlib,json,tarfile,re,datetime,os
R=Path(__file__).resolve().parent
FILES=['REPORT.md','inventory_summary.json','archive_inventory.csv','coverage_gaps.json','readability_checks.json','label_reference.json','study_coverage_anonymous.csv','verification.json','provenance_summary.json','audit.py','package.py','logs/run.jsonl','scripts.sha256']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1024**2),b''):h.update(b)
 return h.hexdigest()
def save(name,x):(R/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
(R/'scripts.sha256').write_text(''.join(sha(R/n)+'  '+n+'\n' for n in ['audit.py','package.py']))
entries=[]
for n in FILES:
 p=R/n;assert p.is_file() and not p.is_symlink();data=p.read_bytes()
 assert not re.search(rb'patient[0-9]+',data,re.I),('patient identifier',n)
 assert not re.search(rb'(?:[?&](?:sig|token|signature|x-amz-credential|x-amz-signature)=)',data,re.I),('credential URL',n)
 assert p.suffix.lower() not in {'.jpg','.jpeg','.png','.dcm','.npy','.xlsx'}
 entries.append({'path':n,'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()})
save('manifest.json',{'purpose':'Shareable allowlist; excludes private and excludes its own hash','files':entries})
bundle=R/'chexpert_asset_inventory_light.tar.gz'
with tarfile.open(bundle,'w:gz') as tf:
 for n in FILES+['manifest.json']:tf.add(R/n,arcname=n,recursive=False)
bhash=sha(bundle);(R/'chexpert_asset_inventory_light.tar.gz.sha256').write_text(bhash+'  '+bundle.name+'\n')
# Read tar headers first, then explicitly extract only safe regular files into R.
verifyroot=R/'package_verification'/'extracted';verifyroot.mkdir(parents=True,exist_ok=True)
expected=set(FILES+['manifest.json']);seen=set();total=0
with tarfile.open(bundle,'r:gz') as tf:
 members=tf.getmembers()
 for m in members:
  parts=PurePosixPath(m.name).parts
  assert m.isfile() and not m.issym() and not m.islnk()
  assert not m.name.startswith('/') and '..' not in parts and '\\' not in m.name
  assert m.name in expected and m.name not in seen
  seen.add(m.name);total+=m.size;assert total<25*1024**2
 assert seen==expected
 for m in members:
  dest=verifyroot/m.name;assert dest.resolve().is_relative_to(verifyroot.resolve())
  dest.parent.mkdir(parents=True,exist_ok=True)
  with tf.extractfile(m) as source,dest.open('wb') as out:
   data=source.read(m.size+1);assert len(data)==m.size;out.write(data)
manifest=json.loads((verifyroot/'manifest.json').read_text())
checked=[]
for e in manifest['files']:
 p=verifyroot/e['path'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'];checked.append(e['path'])
assert sha(verifyroot/'manifest.json')==sha(R/'manifest.json')
save('package_validation.json',{'status':'PASS','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'bundle':bundle.name,'bundle_bytes':bundle.stat().st_size,'bundle_sha256':bhash,'actual_extraction_performed':True,'extraction_directory':'package_verification/extracted','member_count':len(seen),'manifest_payload_files_verified':len(checked),'manifest_file_verified_separately':True,'unsafe_paths':0,'symlinks_or_hardlinks':0,'duplicates':0,'private_files':0,'patient_identifier_pattern_hits':0,'signed_url_pattern_hits':0,'image_files':0,'checked_files':checked})
# Full local artifact fingerprints, never source-asset full hashes. Not in shareable package.
local=[]
for p in sorted(R.rglob('*')):
 if not p.is_file() or p.is_symlink() or 'package_verification' in p.parts or p.name=='server_manifest.json':continue
 local.append({'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':sha(p)})
save('server_manifest.json',{'purpose':'Local artifact manifest; private data stay on old server. Excludes self and duplicate safe-extraction tree.','files':local})
print(json.dumps({'status':'PASS','bundle':str(bundle),'bytes':bundle.stat().st_size,'sha256':bhash,'safely_extracted_members':len(seen),'local_artifact_files':len(local)},ensure_ascii=False))
