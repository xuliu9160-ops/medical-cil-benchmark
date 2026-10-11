from common import *
import csv,collections
M=P/'independent_runs/isbi_multiseed_20260928T034920Z';V=P.parent/'midl_validation/20261005T012001Z'
rows=list(csv.DictReader((M/'derived/RUN_SUMMARY.csv').open()));settings=list(csv.DictReader((M/'derived/SEED_SUMMARY.csv').open()));catalog=list(csv.DictReader((M/'RUN_CATALOG.csv').open()));idx=list(csv.DictReader((M/'SERVER_ASSET_INDEX.csv').open()));assert len(rows)==69 and len(settings)==23 and collections.Counter(r['status'] for r in rows)=={'COMPLETED':55,'REUSED':14}
assets=[]
used={x for r in rows for x in r['actual_run_ids'].split(';')};assert used <= {r['run_id'] for r in catalog}
for row in catalog:
 if row['run_id'] not in used:continue
 root=Path(row['server_path']);entry=dict(row);entry['current_status']=read(root/'status.json') if (root/'status.json').exists() else None;entry['environment']=read(root/'environment.json') if (root/'environment.json').exists() else None;entry['assets']=[a for a in idx if a['run_id']==root.name]
 assets.append(entry)
write(R/'adoption_69_final.json',{'utc':utc(),'summary69':rows,'settings23':settings,'final_adopted_catalog':assets,'all_nonadopted_catalog_rows':[r for r in catalog if r['run_id'] not in used],'fixed_replacement_map':list(csv.DictReader((M/'REPLACEMENT_MAP.csv').open())),'excluded25':read(M/'EXCLUDED_V2.json'),'historical_adoption':read(M/'HISTORICAL_REFERENCES_V2.json'),'reason':'M completion + PAPER_SELECTION nested v2 + actual final rows; no outcome selection','reference_adoption_map_sha256':sha(R/'reference_adoption_map.json'),'M_SERVER_ASSET_INDEX_sha256':sha(M/'SERVER_ASSET_INDEX.csv')})
print('69 rows /23 settings adopted; catalog records',len(assets))
