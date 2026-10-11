from common import *
import csv,copy,collections
M=P/'independent_runs/isbi_multiseed_20260928T034920Z';V=P.parent/'midl_validation/20261005T012001Z'
GPUS={2028:(0,'@GPU0_UUID@'),2029:(1,'@GPU1_UUID@')}
rows=list(csv.DictReader((M/'RUN_CATALOG.csv').open()));assets=[]
for x in rows:
 if x['family']!='four' or x['system']!='U':continue
 key=x.get('method_key') or x['method'];root=Path(x['server_path']);a={'key':key,'seed':int(x['seed']),'run_id':root.name,'run_root':str(root),'completed':read(root/'status.json')['status']=='COMPLETED','adoption':'M final RUN_CATALOG + fixed REPLACEMENT_MAP; independent of scores','replacement_of':x.get('replacement_of'),'stages':[]}
 for st in (['Joint'] if key=='joint' else ['T0','T1','T2','T3']):
  preds={}
  for split in ['dev','test']:
   f=root/'predictions'/(('dev_step_027170.parquet' if split=='dev' else 'test_matched.parquet') if st=='Joint' else f'{split}_{st}.parquet');d={'path':str(f),'exists':f.exists()}
   if f.exists():
    before=f.stat();h=sha(f);after=f.stat();d.update(bytes=before.st_size,mtime_ns=before.st_mtime_ns,sha256=h,stable=(before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns))
   preds[split]=d
  a['stages'].append({'stage':st,'predictions':preds})
 assets.append(a)
assert len(assets)==45 and all(a['completed'] for a in assets)
assert all(len([a for a in assets if a['seed']==s and a['key']!='joint'])==14 for s in [2027,2028,2029])
write(R/'asset_catalog.json',{'utc':utc(),'assets':assets})
write(R/'reference_adoption_map.json',{'utc':utc(),'M_rows':69,'M_settings':23,'assets':assets,'V_2027_strengths':read(V/'configs/c_matrix.json'),'source_hashes':{str(p):sha(p) for p in [M/'RUN_CATALOG.csv',M/'REPLACEMENT_MAP.csv',M/'completion.json',V/'training_freeze.json',V/'asset_catalog.json']}})
jobs=[]
for seed in [2028,2029]:
 for fam,values in [('ewc',[3000.,30000.]),('si',[300.,3000.]),('lwf',[.5,3.])]:
  ref=next(a for a in assets if a['seed']==seed and a['key']==fam);root=Path(ref['run_root'])
  for tag,value in zip(['low','high'],values):
   name=f'{fam}_{tag}_s{seed}';config=read(M/'configs'/f'isbi_four_U_{fam}_all_s{seed}_plan.json');config['run'].update(run_id=name,output_dir=str(R/'runs'),release_freeze=str(R/'configs'/f'{name}_freeze.json'));write(R/'configs'/f'{name}_plan.json',config)
   assert all(config['run'][k]==seed for k in ['base_data_order_seed','head_init_seed','model_init_seed']);assert config['run']['model_config']['head_init_seed']==seed
   jobs.append({'name':name,'method':fam,'seed':seed,'physical_gpu':GPUS[seed][0],'gpu_uuid':GPUS[seed][1],'strength':value,'point':tag,'plan':str(R/'configs'/f'{name}_plan.json'),'t0':str(root/'checkpoints/complete_T0.pt'),'canonical_t0':str(root/'checkpoints/canonical_T0.pt'),'reference':str(root),'damping':.1 if fam=='si' else None,'temperature':2 if fam=='lwf' else None,'new_updates':18120,'test_enabled':False})
write(R/'configs/c_matrix.json',jobs)
plan={'utc':utc(),'target':'MIDL2027 Special Track','status':'FROZEN_BEFORE_NEW_TRAINING_OR_SELECTION','jobs':jobs,'formal_new_updates':217440,'new_T0_updates':0,'stages':{'T1':6040,'T2':6040,'T3':6040},'seeds':[2027,2028,2029],'base_pool':sorted(set(a['key'] for a in assets if a['key']!='joint')),'extended_pool_additions':['ewc_low','ewc_high','si_low','si_high','lwf_low','lwf_high'],'Joint':'offline retraining reference excluded from selection','point_unit':'image/volume; never patient means','retention':{'cells':[['Cardiomegaly','native_2d','T0'],['Cardiomegaly','native_3d','T0'],['Pleural Effusion','native_2d','T2'],['Pleural Effusion','native_3d','T2']],'loss':'AUROC_tau - AUROC_T3 signed','Fws':'max all four required cells','Fmean':'mean same four','AP_F':'original 14 old classes, max historical AP minus final AP'},'selection':{'primary':['max_dev_mAP','Fws<=epsilon_then_max_dev_mAP'],'epsilon_primary':.02,'epsilon_sensitivity':[.01,.03,.05],'auxiliary':['max_macro_AUROC','max_source_balanced_AUROC','min_AP_F','min_Fmean'],'ties':['primary objective at full precision','min Fws','stable config ID'],'tolerance':1e-12,'missing':'INDETERMINATE','no_feasible':'NO_FEASIBLE','test_Fws_audit_threshold':.05,'seed_summary':'mean/sample SD ddof=1; counts denominator3'},'family_gate':{'threshold':.03,'criterion':'Fws(dev-max-mAP)-Fws(dev-min-Fws)>=.03','tie_order':['reference','low','high'],'separate_by_seed':True,'test_entry':'seal all 9 dev points per family before new test for that family; PASS/FAIL both evaluated','2027_gate':'retain V immutable; historical tests already visible; no preregistration claim'},'bootstrap':{'repeats':10000,'seed':271828,'unit':'paired patient clusters; source-independent draws; fixed thresholds; Fws recomputed','CI':'percentile .025/.975, require >=90% valid','scope':['six MAS CM CXR retention difference pairs','deduplicated primary epsilon2 winner pairs for 14/20 pools','per seed family gate winner pairs'],'conditional_on':'dev-selected fixed models; excludes selection uncertainty'},'thresholds':read(V/'evaluation_plan.json')['thresholds'],'negative_flips':{'configs':'primary 14/20 winners plus MAS three and SI reference, deduplicated','cells':'four retention cells only; two inherited thresholds','unit':'positive image/volume 2x2; patient clusters only','identity':'sensitivity change = new detections/all positives - lost detections/all positives'},'Joint_update':{'old':'adopted vanilla FT common T0 and its dev thresholds each seed','classes':'six T0 classes and legal sources; shared Lung Opacity/Cardiomegaly; never PE'},'S':{'fractions':[.1,.25,.5,.75,1.],'repeats':500,'full_sample_repeats':1,'seed':161803,'sampling':'patients without replacement by source, shared across all models/stages','scope':['test MAS.25-MAS1 CM CXR retention variation each seed','dev14 reselection then fixed full test lookup'],'no_nested_bootstrap':True,'no_power_claim':True,'G1':'only known D G1 content group dev records; no bootstrap/inference/threshold refit/cleaning/retraining'},'B2':{'validation':'reuse existing 111 slots, 200 studies/patients, 202 frontal images','test':'111 original10 slots only if directed asset check succeeds; else WAITING_ASSET','MAS_pairs':'six paired10000 CM retention differences; no double-source Fws','labels':'observed0/1 only; unknown never negative','RAD':'not authorized'},'resource':{'one_sequence_per_card':True,'cpu_threads':1,'no_old_queue_mutation':True,'no_lock_inode_replacement':True},'delivery':'anonymous aggregate light package; private IDs/predictions/weights stay server','cost':'separate reused/new training/consolidation/inference/statistics; GPU wallclock not pure algorithm speed'}
write(R/'plan.json',plan);(R/'plan.sha256').write_text(sha(R/'plan.json')+'  plan.json\n')
checks=[]
for p,expected in [(M.parent/'isbi_multiseed_20260928T034920Z_v2_evidence.zip','325a586f8bf9ee1dac8628f288d1c661f3214f7c7e1892f4b3ed07fb9f89895f'),(V/'midl_validation_light.tar.gz','d55e7d253c0e700f44f66e5ed5b3bc007f6f2c7d7e74d10466b8425440c7f0a3')]:
 h=sha(p);checks.append({'path':str(p),'bytes':p.stat().st_size,'sha256':h,'expected':expected,'match':h==expected});assert h==expected
write(R/'evidence/input_package_verification.json',checks)
write(R/'status.json',{'utc':utc(),'T':'PREPARING_TECHNICAL_ACCEPTANCE','A2':'READY_EXISTING_PREDICTIONS','B2':'ASSET_CHECK_PENDING','S':'READY','new_formal_updates':0,'R':str(R)})
print('prepared',len(assets),'assets',len(jobs),'jobs',flush=True)
