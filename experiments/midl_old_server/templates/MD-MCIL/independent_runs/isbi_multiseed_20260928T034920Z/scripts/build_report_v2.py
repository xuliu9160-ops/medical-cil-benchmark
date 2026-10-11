"""Generate v2-only aggregation; preserve historical report and scientific runners."""
from pathlib import Path
from runtime import B
p=B/'revisions/isbi_v2_20261003/before/independent_runs/isbi_multiseed_20260928T034920Z/scripts/report.py';s=p.read_text()
s=s.replace('len(settings)==33','len(settings)==23').replace('len(summaries)==99','len(summaries)==69').replace('for r in summaries})==99','for r in summaries})==69')
s=s.replace("'target_systems':74", "'target_systems':55").replace("'target_model_sequences':80", "'target_model_sequences':61").replace("'total_settings':33", "'total_settings':23").replace("'single_seed_summary_rows':99", "'single_seed_summary_rows':69").replace('new_model_sequences_planned=80','new_model_sequences_planned=61')
s=s.replace("if new and seed==2027 else ''", "if new and seed==2027 and new.get('group')=='E' else ''").replace("if new and seed==2027:hist.append", "if new and seed==2027 and new.get('group')=='E':hist.append")
s=s.replace("'variant':'strength_2' if family=='four' and method in ['ewc','si'] else 'original'", "'variant':'strength_2' if family=='four' and method in ['ewc','si'] else method if method.startswith('mas_lambda_') else 'original'")
# Long-table dev rows inherit frozen identities and replace only split-dependent metrics.
s=s.replace("long.append(r);cells[cname,source]=r;raws.append(r)", """r['split']='test';long.append(r);cells[cname,source]=r;raws.append(r)
      devfile=root/'metrics'/f'dev_{label}_per_class.json'
      if devfile.exists():
       dev=next((v for v in read(devfile) if v['class_name']==cname and v['source']==source),None)
       if dev is not None:long.append({**r,**dev,'split':'dev','source_file':str(devfile),'source_row_0based':next(i for i,v in enumerate(read(devfile)) if v['class_name']==cname and v['source']==source)})""")
# Display names after aggregation, preserving stable machine identity.
needle="out=B/'derived';csvout(out/'SOURCE_DISEASE_METRICS.csv',long)"
s=s.replace(needle,"""for rows in [long,stage_rows,summaries,seedrows,catalog]:
  for row in rows:
   key=row.get('method','');row['method_key']=key
   if key.startswith('mas_lambda_'):
    row['lambda_mas']=0.25 if key.endswith('0p25') else 0.5;row['method']=f"MAS (lambda={row['lambda_mas']})"
   elif key=='mas' and row.get('protocol_family',row.get('family'))=='four' and row.get('system')=='U':row['lambda_mas']=1.0
 from report_v2_extras import excluded_catalog
 catalog.extend(excluded_catalog())
 out=B/'derived';csvout(out/'SOURCE_DISEASE_METRICS.csv',long)""")
s=s.replace("audited=read(B/'evidence/t0_direct_audit.json')", "audited=read(B/'evidence/t0_direct_audit.json')")
s=s.replace("bypath={r['checkpoint']:r for r in audited if r.get('checkpoint')}", """mas_audit=read(B/'revisions/isbi_v2_20261003/MAS_T0_AUDIT.json')
 audited += [{**x,'checkpoint_sha256':x['files'][x['checkpoint']]['sha256']} for x in mas_audit['checks']]
 bypath={r['checkpoint']:r for r in audited if r.get('checkpoint')}""")
s=s.replace("write(B/'completion.json',completion);write(B/'evidence/queue_snapshot.json',qs)", """from report_v2_extras import enrich
 completion=enrich(completion,long,stage_rows,catalog)
 write(B/'completion.json',completion);write(B/'evidence/queue_snapshot.json',qs)""")
a=s.index(" (B/'VALIDATION_REPORT.md').write_text(");z=s.index(" (out/'METRIC_FIELDS.md').write_text(",a)
s=s[:a]+""" from report_v2_extras import documentation
 documentation(completion,validation)
"""+s[z:]
s=s.replace("out=B.parent/(B.name+'_evidence.zip')", "out=B.parent/(B.name+('_v2_evidence.zip' if read(B/'completion.json')['status']=='COMPLETED' else '_v2_progress_evidence.zip'))")
s=s.replace("if p.stat().st_size>20*1024*1024:continue", "if p.stat().st_size>20*1024*1024:continue\n  if p.suffix=='.lock' or p.name.endswith('.log'):continue")
compile(s,'report_v2.py','exec');(B/'scripts/report_v2.py').write_text(s)
# New final fence uses current retained manifest and also requires all six CPU pairs.
s=(B/'revisions/isbi_v2_20261003/before/independent_runs/isbi_multiseed_20260928T034920Z/scripts/finalize.py').read_text().replace("B/'finalization.json'", "B/'finalization_v2.json'").replace("B/'scripts/report.py'", "B/'scripts/report_v2.py'").replace('from report import package','from report_v2 import package').replace("B.name+'_evidence.zip'", "B.name+'_v2_evidence.zip'")
s=s.replace("# No favorable-outcome condition", """from bootstrap_v2 import collect
 rows=collect();assert len(rows)==6 and all(x['status']=='COMPLETED' for x in rows)
 # No favorable-outcome condition""")
compile(s,'finalize_v2.py','exec');(B/'scripts/finalize_v2.py').write_text(s)
