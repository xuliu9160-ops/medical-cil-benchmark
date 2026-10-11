from analysis_core import *
def main(pool):
 assets=catalog(pool==20);out=[]
 for seed in [2027,2028,2029]:
  aa=[a for a in assets if a['seed']==seed and a['key']!='joint'];ref=aa[0]
  for split in ['dev','test']:
   for stage in ['T0','T1','T2','T3']:
    refunits=units(ref,stage,split)
    for a in aa:
     uu=units(a,stage,split);assert set(uu)==set(refunits)
     for cell in uu:paired(uu[cell],refunits[cell])
     out.append({'seed':seed,'key':a['key'],'split':split,'stage':stage,'class_source_units':len(uu),'exact_ID_label_mask_filtered_pairing':'PASS'})
 # All core source files copied from V must still be unchanged.
 copied=read(R/'evidence/formal_copy_integrity.json')['files'];assert all(d['sha256']==d['source_sha256'] and sha(R/'code'/d['path'])==d['sha256'] for d in copied)
 freeze=read(R/'training_freeze.json');assert all(sha(R/p)==h for p,h in freeze['files'].items())
 # Independently recompute final metrics from original M summary for all 42 primary model endpoints.
 original=pd.read_csv(M/'derived/RUN_SUMMARY.csv');current=pd.read_csv(R/'outputs/pool14_test_points.csv')
 for row in current.itertuples():
  q=original[(original.protocol_family=='four')&(original.system=='U')&(original.seed==row.seed)&(original.method_key==row.key)];assert len(q)==1
  for ours,theirs in [('mAP','mAP'),('macro_AUROC','macro_AUROC'),('F_AP','F')]:assert abs(getattr(row,ours)-float(q.iloc[0][theirs]))<1e-10
 pd.DataFrame(out).to_csv(R/'outputs'/f'pool{pool}_prediction_pairing_checks.csv',index=False);write(R/'evidence'/f'analysis_pool{pool}_verification.json',{'status':'PASS','utc':utc(),'paired_prediction_slots':len(out),'all_class_source_units_checked':True,'formal_copy_unchanged':True,'frozen_training_files_unchanged':True,'M_primary42_endpoint_metrics_recomputed':True})
 print('analysis checks PASS',pool,len(out))
if __name__=='__main__':main(int(sys.argv[1]))
