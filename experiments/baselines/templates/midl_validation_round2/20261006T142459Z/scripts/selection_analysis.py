from analysis_core import *
def main(pool):
 start=time.monotonic();assets=catalog(pool==20);incremental=[a for a in assets if a['key']!='joint'];assert len(incremental)==pool*3
 out=R/'outputs';devfile=out/f'pool{pool}_dev_points.json';testfile=out/f'pool{pool}_test_points.json';rows=[];details=[]
 # Seal complete development pool before looking up corresponding fixed tests.
 for a in incremental:
  q,d=point(a,'dev');rows.append(q);details.extend(d)
 write(devfile,rows);sel=selection(rows,pool);write(out/f'pool{pool}_selection_lock.json',{'utc':utc(),'pool':pool,'dev_points_sha256':sha(devfile),'selection_rule_sha256':sha(R/'plan.json'),'selections':sel,'historical_test_visible':True});pd.DataFrame(rows).to_csv(out/f'pool{pool}_dev_points.csv',index=False)
 tests=[]
 for a in incremental:
  q,d=point(a,'test');tests.append(q);details.extend(d)
 write(testfile,tests);pd.DataFrame(tests).to_csv(out/f'pool{pool}_test_points.csv',index=False);pd.DataFrame(details).to_csv(out/f'pool{pool}_class_stage_metrics.csv',index=False)
 selected=evaluate_selections(sel,rows+tests);pd.DataFrame(selected).to_csv(out/f'pool{pool}_selection_results.csv',index=False)
 df=pd.DataFrame(selected);counts=[]
 for (criterion,eps),g in df.groupby(['criterion','epsilon']):
  counts.append({'pool':pool,'criterion':criterion,'epsilon':eps,'planned_seed_denominator':3,'selected':int((g.status=='SELECTED').sum()),'NO_FEASIBLE':int((g.status=='NO_FEASIBLE').sum()),'INDETERMINATE':int((g.status=='INDETERMINATE').sum()),'test_Fws_gt5pp_count':int(g.test_Fws_gt5pp.fillna(False).sum()),'test_evaluable_count':int(g.test_Fws_gt5pp.notna().sum()),'not_a_deployment_failure_probability':True})
 pd.DataFrame(counts).to_csv(out/f'pool{pool}_selection_counts.csv',index=False);df.groupby(['criterion','epsilon'])[[c for c in df if c.startswith('test_') and c not in ['test_Fws_gt5pp']]].agg(['count','mean','std']).to_csv(out/f'pool{pool}_selection_three_seed.csv')
 # Separate additive AP contribution ledger from four-cell mean-to-max retention comparison.
 d=pd.DataFrame(details);d=d[(d.stage=='T3')&(d.split=='test')&d.AP.notna()].copy();d['legal_sources_for_class']=d.groupby(['key','seed','class_id']).AP.transform('count');d['mAP_contribution']=d.AP/d.legal_sources_for_class/18;d.to_csv(out/f'pool{pool}_mAP_contributions.csv',index=False)
 # Known G1 dev-only deletion. Use private recorded content hash references; no other samples or thresholds change.
 private=V/'private/ct_six_records.json'
 if private.exists():
  from remcil.evaluation.artifacts import anonymous_id
  records=[r for e in read(private) if e['id'].startswith('G1') for r in e['manifest_refs'] if r['benchmark_split']=='dev'];assert records
  # ManifestDataset uses scan_id as CT sample identity; prove mapping against prediction identities.
  exclude=sorted(set(anonymous_id('native_3d',r['scan_id']) for r in records));first=units(incremental[0],'T0','dev')['native_3d',1];assert all(x in set(first['ids']) for x in exclude),'private G1 prediction ID mapping missing'
  write(R/'private'/f'G1_pool{pool}_mapping.json',{'content_hashes':sorted(set(r['processed_checksum'] for r in records)),'all_references':records,'excluded_prediction_ids':exclude,'unique_patient_count':len(set(r['patient_id'] for r in records))})
  sensitivity=[]
  for a in incremental:q,_=point(a,'dev',exclude);sensitivity.append(q)
  pd.DataFrame(sensitivity).to_csv(out/f'pool{pool}_G1_dev_points.csv',index=False);selsecond=selection(sensitivity,pool);changes=[]
  for a,b in zip(sel,selsecond):changes.append({**b,'original_key':a['key'],'original_status':a['status'],'changed':(a['key'],a['status'])!=(b['key'],b['status'])})
  pd.DataFrame(changes).to_csv(out/f'pool{pool}_G1_selection.csv',index=False);write(out/f'G1_pool{pool}_completion.json',{'status':'COMPLETE','unique_dev_records':len(exclude),'unique_dev_patients':len(set(r['patient_id'] for r in records)),'stage_references':len(records),'changed_selections':sum(x['changed'] for x in changes),'no_retraining_or_cleaning':True,'training_contamination_not_removed':True,'utc':utc()})
 else:write(out/f'G1_pool{pool}_completion.json',{'status':'WAITING_ASSET','missing':'V private ct_six_records mapping'})
 write(out/f'pool{pool}_completion.json',{'status':'COMPLETE_POINTS_SELECTION','utc':utc(),'pool':pool,'seeds':3,'seconds':time.monotonic()-start,'CI':'separate paired_pairs outputs','negative_flips':'separate clinical outputs'})
 from verify_analysis import main as verify
 verify(pool)
 if pool==20:
  import subprocess
  subprocess.run([sys.executable,'-B',str(R/'scripts/verify_final_states.py')],check=True,env={**os.environ,'CUDA_VISIBLE_DEVICES':''})
 print('selection complete pool',pool,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
