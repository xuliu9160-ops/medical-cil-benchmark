"""Six-record CPU read-only acquisition. All private paths/rows remain private."""
import os,sys,json,hashlib,datetime,csv,gc,subprocess
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
pa.set_cpu_count(1);pa.set_io_thread_count(1)
R=Path(__file__).resolve().parents[1];P=Path('@WORKSPACE@/MD-MCIL')
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def write(p,v):p.write_text(json.dumps(v,indent=2,ensure_ascii=False,allow_nan=False,default=str)+'\n')
def stat(p):
 s=p.stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev)
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(4<<20),b''):h.update(b)
 return h.hexdigest()
stability=[]
def acquire(p,reader=None):
 p=Path(p);row={'path':str(p),'resolved':str(p.resolve()),'utc_start':utc(),'exists':p.exists()}
 if not p.is_file():stability.append(row);return None
 row['before']=stat(p);row['sha256_before']=sha(p);v=reader(p) if reader else None;row['sha256_after']=sha(p);row['after']=stat(p);row['utc_end']=utc();row['stable']=row['before']==row['after'] and row['sha256_before']==row['sha256_after'];stability.append(row)
 if not row['stable']:raise RuntimeError('unstable metadata '+str(p))
 return v
records=json.load(open(R/'private/ct_manifest_records.json'));proto=acquire(P/'data/benchmark_v0.2.0/protocol.json',lambda p:json.loads(p.read_text()));classes=proto['global_classes'];build=acquire(P/'data/benchmark_v0.1.1/build_config.json',lambda p:json.loads(p.read_text()));pilot=acquire(P/'independent_runs/vanilla_pilot_20260909T033208Z/pilot_config.json',lambda p:json.loads(p.read_text()))
for f in sorted((P/'data/benchmark_v0.2.0/manifests').glob('ctrate_*.parquet')):acquire(f)
hashes=['25516fd75294c783891759e369a838ac0574ca2687873097892412523b7bc16e','63817d28f48ab1b0bf344ed02759789c484e93ae0bd8a65ac35686914ddff940','dc66ec4c8e94ccf542bfe033b839c3f60af8575c147c64a8d0a593c2980c5e94']
private=[];public=[]
for gi,h in enumerate(hashes,1):
 paths=sorted(set(x['processed_path'] for x in records if x['processed_checksum']==h));assert len(paths)==2
 for ri,path in enumerate(paths,1):
  refs=[x for x in records if x['processed_path']==path];x=refs[0];anon=f'G{gi}R{ri}';entry={'id':anon,'manifest_refs':refs,'logs':{},'csv':{},'raw_candidates':[]};pub={'id':anon,'processed_checksum':h,'manifest_refs':[q['manifest'] for q in refs],'labels':x['global_target_vector'],'valid_mask':x['source_valid_label_mask']}
  cp=Path(build['cache_root'])/path;before=stat(cp);actual=sha(cp);a=np.load(cp,allow_pickle=False);assert list(a.shape)==[112]*3 and a.dtype==np.int16;pub['cache']={'actual_sha256':actual,'matches_frozen':actual==h,'shape':list(a.shape),'dtype':str(a.dtype),'min':int(a.min()),'max':int(a.max()),'std':float(a.std()),'stable':before==stat(cp)};entry['cache']={'path':str(cp),'resolved':str(cp.resolve()),'stat':before};del a
  raw=x['raw_path'];candidates=[('pilot_root_plus_raw',Path(pilot['roots']['native_3d'])/raw),('formal_root_plus_raw',P/'source_data/ctrate_media'/raw),('formal_strip_dataset',P/'source_data/ctrate_media'/raw.removeprefix('dataset/'))];seen={};pub['raw']=[]
  for origin,f in candidates:
   info={'origin':origin,'path':str(f),'resolved':str(f.resolve()),'exists':f.is_file()};entry['raw_candidates'].append(info)
   if not f.is_file():continue
   if str(f.resolve()) in seen:info['same_target_as']=seen[str(f.resolve())];continue
   seen[str(f.resolve())]=origin;b=stat(f);t=utc();digest=sha(f);q={'origin':origin,'bytes':b['size'],'sha256':digest,'utc_start':t,'utc_end':utc(),'stable':b==stat(f)};info.update(q)
   try:
    import nibabel as nib
    im=nib.load(str(f));stored=im.dataobj.get_unscaled();scaled=np.asanyarray(im.dataobj)
    def arr(a):
     header=json.dumps({'shape':list(a.shape),'dtype':str(a.dtype),'order':'C'},sort_keys=True).encode();return {'shape':list(a.shape),'dtype':str(a.dtype),'sha256_header_then_C_bytes':hashlib.sha256(header+a.tobytes(order='C')).hexdigest(),'finite':bool(np.isfinite(a).all()),'min':float(np.nanmin(a)),'max':float(np.nanmax(a))}
    def clean(a):return None if a is None else np.where(np.isfinite(a),a,np.nan).tolist()
    q.update(stored=arr(stored),scaled=arr(scaled),slope=float(im.dataobj.slope),intercept=float(im.dataobj.inter),affine=clean(im.affine),spacing=[float(z) for z in im.header.get_zooms()],orientation=list(nib.aff2axcodes(im.affine)))
    for key in ['qform','sform']:
     mat,code=getattr(im,'get_'+key)(coded=True);q[key]={'matrix':clean(mat),'code':int(code)}
    del stored,scaled,im;gc.collect()
   except Exception as e:q['decode_error']=repr(e)
   pub['raw'].append(q)
  keyset={str(x[k]) for k in ['scan_id','reconstruction_id','raw_path','processed_path'] if x[k]};keyset.add(Path(raw).name);entry['match_keys']=sorted(keyset);private.append(entry);public.append(pub)
  write(R/'private/ct_acquisition.partial.json',private);write(R/'outputs/D_six_records.partial.json',public);print('acquired',anon,flush=True)
# Read only explicitly registered logs; preserve every match and physical order.
logs=[P/'data/benchmark_v0.1.1/adopted_cache.jsonl',P/'data/benchmark_v0.1.1/ct_qc.jsonl',Path(build['bindings']['native_3d']),Path(pilot['local_root'])/'private_ct_journal.jsonl',Path(pilot['shared_ct_journal'])]
for f in dict.fromkeys(logs):
 def readlog(p):
  hits={x['id']:[] for x in private}
  with p.open() as stream:
   for no,line in enumerate(stream,1):
    for x in private:
     if any(k in line for k in x['match_keys']):
      try:v=json.loads(line)
      except Exception:v={'unparsed_line':line}
      hits[x['id']].append({'line':no,'record':v})
  return hits
 hits=acquire(f,readlog)
 for x,pub in zip(private,public):
  x['logs'][str(f)]=(hits or {}).get(x['id'],[]);pub.setdefault('log_hit_counts',{})[f.name]=len(x['logs'][str(f)])
 print('log read',f.name,flush=True)
# Physical CSV column order and all exact VolumeName matches, no first-row deduplication.
for split in ['train','valid']:
 f=P/f'source_data/ctrate_metadata/multi_abnormality_labels/{split}_predicted_labels.csv'
 def readcsv(p):
  out={x['id']:[] for x in private}
  with p.open(newline='') as stream:
   reader=csv.DictReader(stream);columns=reader.fieldnames
   for no,row in enumerate(reader,2):
    for x in private:
     if row.get('VolumeName')==Path(x['manifest_refs'][0]['raw_path']).name:out[x['id']].append({'physical_line':no,'columns':columns,'row':row})
  return out
 hits=acquire(f,readcsv)
 for x,pub in zip(private,public):x['csv'][str(f)]=(hits or {}).get(x['id'],[]);pub.setdefault('csv_hit_counts',{})[f.name]=len(x['csv'][str(f)])
# Versioned metadata only; six matching identities, fixed-dev references retained.
for root in [Path(pilot['manifest_dir']),P/'data/benchmark_v0.1.1/manifests',Path(build['source_manifest_dir'])]:
 for f in sorted(root.glob('ctrate_*.parquet')):
  def readpq(p):
   out=[]
   for no,row in enumerate(pq.read_table(p).to_pylist(),1):
    for x in private:
     if row.get('scan_id')==x['manifest_refs'][0]['scan_id'] or row.get('raw_path')==x['manifest_refs'][0]['raw_path']:out.append({'id':x['id'],'row':no,'record':row})
   return out
  hits=acquire(f,readpq)
  if hits:write(R/'private'/('ct_'+root.parent.name+'_'+f.stem+'.json'),hits)
code=Path(pilot['code_root']);mapping=code/build['label_mapping'];acquire(mapping,lambda p:(R/'private/ct_label_mapping.yaml').write_bytes(p.read_bytes()))
source_files=['scripts/wp7_convert_ct.py','src/remcil/data/volume_preprocess.py','src/remcil/data/texture_stats.py','src/remcil/data/volume_qc.py'];hh=hashlib.sha256();source=[]
for rel in source_files:
 f=code/rel;acquire(f);source.append({'path':str(f),'resolved':str(f.resolve()),'exists':f.exists(),'sha256':sha(f) if f.exists() else None})
 if f.exists():hh.update(f.read_bytes())
hh.update(b"InputConfig(name='body_iso', shape=(112, 112, 112), isotropic_mm=None, crop_to_body=True, hu_floor=-1024.0, description='DM-009: label-free body bounding box, then resize into 112^3')")
deps={}
for name in ['numpy','nibabel','scipy','torch']:
 try:m=__import__(name);deps[name]=m.__version__
 except Exception as e:deps[name]=repr(e)
for f in [P/'independent_runs/vanilla_pilot_20260909T033208Z/evidence/private_changes.patch',P/'independent_runs/vanilla_pilot_20260909T033208Z/evidence/source_snapshot_hashes.json']:acquire(f)
write(R/'private/ct_six_records.json',private);write(R/'private/ct_metadata_stability.json',stability);write(R/'private/ct_code_provenance.json',{'code_root':str(code),'resolved':str(code.resolve()),'files':source,'joint_hash':hh.hexdigest(),'dependencies':deps})
groups=[]
for gi in range(3):
 a,b=public[2*gi:2*gi+2];diff=[classes[i] for i,(x,y) in enumerate(zip(a['labels'],b['labels'])) if x!=y];groups.append({'group':f'G{gi+1}','label_difference_classes':diff,'difference_count':len(diff),'raw_file_equal':bool(a['raw'] and b['raw'] and a['raw'][0]['sha256']==b['raw'][0]['sha256']),'root_cause':'UNDETERMINED'})
write(R/'outputs/D_six_records.json',{'status':'INDETERMINATE','scope':'six records only; evidence acquired, CSV mapping/log chronology interpretation pending','records':public,'groups':groups,'metadata_stable':all(x.get('stable',True) for x in stability),'replay':'EXACT_REPLAY_UNAVAILABLE','replay_reason':'historical numerical dependency equality not yet established','code_joint_hash':hh.hexdigest(),'dependencies':deps,'completed_utc':utc()})
print('D acquisition complete',flush=True)
