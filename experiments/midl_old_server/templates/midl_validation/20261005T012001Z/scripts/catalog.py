from common import *
import csv,collections
B=P/'independent_runs/isbi_multiseed_20260928T034920Z';rows=list(csv.DictReader(open(B/'RUN_CATALOG.csv')));wanted={'vanilla','ewc','si','mas','lwf','rebll','derpp','joint','mas_lambda_0p5','mas_lambda_0p25'};assets=[]
for x in rows:
 key=x.get('method_key') or x['method']
 if x['family']!='four' or x['system']!='U' or key not in wanted:continue
 root=Path(x['server_path']);status=read(root/'status.json') if (root/'status.json').exists() else {};cfg=read(root/'resolved_config.json') if (root/'resolved_config.json').exists() else {};prov=read(root/'provenance.json') if (root/'provenance.json').exists() else {};manifest=read(root/'run_manifest.json') if (root/'run_manifest.json').exists() else {};env=read(root/'environment.json') if (root/'environment.json').exists() else {}
 a={'key':key,'seed':int(x['seed']),'logical_id':x.get('system_id'),'run_id':root.name,'run_root':str(root),'adoption':'designated RUN_CATALOG.csv with REPLACEMENT_MAP; no score choice','replacement_of':x.get('replacement_of'),'source_status':status,'completed':status.get('status')=='COMPLETED','config':cfg,'provenance':prov,'environment':env,'stages':[]}
 for stage in (['Joint'] if key=='joint' else ['T0','T1','T2','T3']):
  s={'stage':stage,'predictions':{},'checkpoints':[]}
  for split in ['dev','test']:
   f=root/'predictions'/(('dev_step_027170.parquet' if split=='dev' else 'test_matched.parquet') if stage=='Joint' else f'{split}_{stage}.parquet')
   rec={'path':str(f),'exists':f.exists()}
   if f.exists():
    before=f.stat();h=sha(f);after=f.stat();rec.update(bytes=before.st_size,mtime_ns=before.st_mtime_ns,sha256=h,read_utc=utc(),stable=(before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns))
   s['predictions'][split]=rec
  for filename in (['matched.pt','complete.pt'] if stage=='Joint' else [f'canonical_{stage}.pt',f'complete_{stage}.pt']):
   f=root/'checkpoints'/filename;rec={'path':str(f),'exists':f.exists()}
   if f.exists():rec.update(bytes=f.stat().st_size,mtime_ns=f.stat().st_mtime_ns,model_tensor_sha256=manifest.get('stage_anchors',{}).get(stage),fingerprint_status='inherited declared stage anchor; weight bytes not rehashed')
   s['checkpoints'].append(rec)
  a['stages'].append(s)
 assets.append(a)
assert len(assets)==30,(len(assets),collections.Counter(x['key'] for x in assets))
write(R/'asset_catalog.json',{'utc':utc(),'selection_sources':[str(B/'RUN_CATALOG.csv'),str(B/'REPLACEMENT_MAP.csv')],'assets':assets,'scope':'main A/B matrix only, adopted immutable completed systems; original 69/23/6 final coverage owned by original window'})
with (R/'asset_catalog.csv').open('w',newline='') as f:
 fields=['key','seed','logical_id','run_id','run_root','completed','replacement_of'];w=csv.DictWriter(f,fieldnames=fields,extrasaction='ignore');w.writeheader();w.writerows(assets)
print('catalog',len(assets),'completed',sum(x['completed'] for x in assets),'missing predictions',sum(not p['exists'] for a in assets for s in a['stages'] for p in s['predictions'].values()),flush=True)
