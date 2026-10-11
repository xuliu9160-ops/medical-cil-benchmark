"""Read-only archive, external checksum and per-member verification."""
import csv, hashlib, io, json, tarfile
from pathlib import Path, PurePosixPath
R=Path(__file__).resolve().parents[1]
def digest_stream(f):
 h=hashlib.sha256()
 for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
def verify(archive=None):
 archive=Path(archive or R/'midl_validation_light.tar.gz')
 with archive.open('rb') as f:actual=digest_stream(f)
 expected=Path(str(archive)+'.sha256').read_text().split()[0]
 assert actual==expected,'archive SHA mismatch'
 with tarfile.open(archive,'r:gz') as t:
  members=t.getmembers(); names=[m.name for m in members]
  assert len(names)==len(set(names)),'duplicate archive member'
  for m in members:
   p=PurePosixPath(m.name)
   assert m.isfile() and not p.is_absolute() and '..' not in p.parts,'unsafe archive member'
  rows=list(csv.DictReader(io.StringIO(t.extractfile('FILE_MANIFEST.csv').read().decode())))
  assert set(names)=={q['path'] for q in rows}|{'FILE_MANIFEST.csv'},'inventory mismatch'
  for q in rows:
   m=t.getmember(q['path']);assert m.size==int(q['bytes'])
   assert digest_stream(t.extractfile(m))==q['sha256'],q['path']
 return {'status':'PASS','archive':str(archive),'sha256':actual,'verified_files':len(rows),'manifest_self_hash_excluded':True}
if __name__=='__main__':print(json.dumps(verify(),indent=2))
