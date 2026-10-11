from common import *
import shutil,collections
start=utc();record=read(RAW.parent/'radchestct_record.json');files={a['key']:a for a in record['files']}
shutil.copy2(RAW.parent/'radchestct_record.json',R/'private/zenodo_record.original.json')
shutil.copy2(RAW.parent/'radchestct_download.log',R/'private/download.original.log')
write('evidence/download_source.json',{'record_sha256':sha(RAW.parent/'radchestct_record.json'),'download_log_sha256':sha(RAW.parent/'radchestct_download.log'),'download_code_sha256':sha(RAW.parent/'download_radchestct.py'),'download_checks':'size only; MD5 must be verified now','record_created':record.get('created'),'record_updated':record.get('updated'),'record_id':record['id'],'description':record['metadata']['description']})
actual={p.name for p in RAW.iterdir() if p.is_file()};expected=set(files)
inv={'expected_files':len(expected),'actual_files':len(actual),'missing':sorted(expected-actual),'extra':sorted(actual-expected),'wrong_size':[],'npz':sum(n.endswith('.npz') for n in actual),'csv':sum(n.endswith('.csv') for n in actual),'bytes':sum((RAW/n).stat().st_size for n in actual),'official_checksum_algorithms':sorted(set(x['checksum'].split(':')[0] for x in files.values()))}
for n in sorted(expected&actual):
 if (RAW/n).stat().st_size!=files[n]['size']:inv['wrong_size'].append(n)
write('evidence/release_inventory.json',inv);assert not inv['missing'] and not inv['extra'] and not inv['wrong_size'];assert inv['npz']==3630 and inv['csv']==7
schemas={};tables={};csv_checks=[]
for n in sorted(n for n in expected if n.endswith('.csv')):
 payload=(RAW/n).read_bytes();md5=hashlib.md5(payload).hexdigest();assert 'md5:'+md5==files[n]['checksum'],n
 with (RAW/n).open() as f:
  reader=csv.DictReader(f);rows=list(reader);columns=reader.fieldnames
 schemas[n]={'rows':len(rows),'columns':columns,'duplicate_full_rows':len(rows)-len({tuple(r.items()) for r in rows})}
 tables[n]=rows;csv_checks.append({'file':n,'bytes':len(payload),'official_md5':files[n]['checksum'],'actual_md5':md5,'sha256':hashlib.sha256(payload).hexdigest(),'status':'PASS'})
write('evidence/csv_schema.json',schemas);write('evidence/csv_checksums.json',csv_checks)
summary=tables['Summary_3630.csv'];assert len(summary)==3630
# No name-based patient inference: NoteAcc explicitly joins label and metadata, VolumeAcc explicitly joins raw file.
def unique(rows,key):
 out={}
 for row in rows:
  k=row[key];assert k and k not in out,('nonunique',key,k);out[k]=row
 return out
sm=unique(summary,'NoteAcc_DEID');md=unique(tables['CT_Scan_Metadata_Complete_35747.csv'],'NoteAcc_DEID');ex=unique(tables['Extrema_35747.csv'],'NoteAcc_DEID');ind=unique(tables['Indications_35747.csv'],'NoteAcc_DEID')
lung=['left_upper','left_mid','left_lower','right_upper','right_mid','right_lower','right_lung','left_lung','lung']
classes=[('Cardiomegaly','cardiomegaly',['heart'],1,'T0'),('Pleural Effusion','pleural_effusion',lung,10,'T2'),('Lung Opacity','opacity',lung,0,'T0'),('Atelectasis','atelectasis',lung,6,'T1'),('Consolidation','consolidation',lung,14,'T3')]
mapping={'created_utc':utc(),'prediction_accessed':False,'reference_standard':'SARLE report extraction; binary 0=not extracted, 1=extracted; not medically certain negative or volumetric consensus','unknown_rule':'any explicit 1 => positive; all listed fields explicit 0 => negative; otherwise mask; missing row excluded','targets':{name:{'RAD_fields':[d+'*'+l for l in loc],'mapping':'DIRECT' if len(loc)==1 else 'AGGREGATED','formula':'OR explicit positives; negative requires all listed locations zero','global_class_id':cid,'first_legal_stage':stage,'semantic_note':'operational lung-located opacity only; no groundglass/airspace_disease OR' if name=='Lung Opacity' else 'named abnormality limited to declared anatomic locations','evidence':['Zenodo record description','sarle-labeler pinned vocabulary_ct, vocabulary_locations, term_search.py return_temp_for_location_search / labels_for_each_file'] } for name,d,loc,cid,stage in classes},'remaining_13_targets':'UNSUPPORTED_NOT_MAPPED; no additional mapping engineering'}
write('label_mapping.frozen.json',mapping)
labels={};allvalues=collections.Counter();heads=[]
for split in ['imgtrain','imgvalid','imgtest']:
 n=split+'_Abnormality_and_Location_Labels.csv';heads.append(schemas[n]['columns'])
 for row in tables[n]:
  sid=row['NoteAcc_DEID'];assert sid not in labels,('duplicate label',sid)
  allvalues.update(v for k,v in row.items() if k!='NoteAcc_DEID');labels[sid]=(split,row)
assert heads[0]==heads[1]==heads[2];assert set(labels)==set(sm);assert set(allvalues)<= {'0.0','1.0','0','1',''}
cohort=[]
for sid in sorted(sm):
 s=sm[sid];m=md[sid];e=ex[sid];sp,l=labels[sid]
 assert s['MRN_DEID']==m['MRN_DEID']==e['MRN_DEID']==ind[sid]['MRN_DEID'];assert s['Subset_Assigned']==m['Subset_Assigned']==e['Subset_Assigned'];assert {'imgtrain':'imgtrain','imgvalid_a':'imgvalid','imgtest_a':'imgtest','imgtest_b':'imgtest','imgtest_c':'imgtest','imgtest_d':'imgtest'}[s['Subset_Assigned']]==sp;assert s['Set_Assigned']==m['Set_Assigned']==e['Set_Assigned']
 name=m['VolumeAcc_DEID'];assert name==e['VolumeAcc_DEID'] and name in actual and name.endswith('.npz')
 y={}
 for target,item in mapping['targets'].items():
  vals=[l[k] for k in item['RAD_fields']];y[target]=1 if any(v in ['1','1.0'] for v in vals) else (0 if all(v in ['0','0.0'] for v in vals) else None)
 cohort.append({'scan_id':sid,'patient_id':s['MRN_DEID'],'file':name,'official_split':sp,'official_assignment':s['Set_Assigned'],'targets':y,'metadata':m,'extrema':e,'raw_stat':stat(RAW/name),'official_size':files[name]['size'],'official_checksum':files[name]['checksum']})
assert len({c['file'] for c in cohort})==3630
assert {c['file'] for c in cohort}=={n for n in expected if n.endswith('.npz')}
write('private/cohort.before_decode.json',cohort)
support=[]
for target in mapping['targets']:
 y=[c for c in cohort if c['targets'][target] is not None]
 support.append({'disease':target,'valid_scans':len(y),'valid_patients':len({c['patient_id'] for c in y}),'positive_scans':sum(c['targets'][target]==1 for c in y),'negative_scans':sum(c['targets'][target]==0 for c in y),'positive_patients':len({c['patient_id'] for c in y if c['targets'][target]==1}),'negative_patients':len({c['patient_id'] for c in y if c['targets'][target]==0}),'unknown_scans':len(cohort)-len(y),'scope':'before input QC; positive/negative patient counts may overlap'})
csvwrite('outputs/label_support.before_input_qc.csv',support)
geom={k:dict(collections.Counter(c['metadata'][k] for c in cohort)) for k in ['orig_orientation','final_spacing','orig_gantry_tilt','zdiffs_all_equal']}
write('evidence/csv_identity_audit.json',{'status':'PASS','labels_value_counts':dict(allvalues),'release_scans':len(cohort),'patients':len({c['patient_id'] for c in cohort}),'official_split':dict(collections.Counter(c['official_split'] for c in cohort)),'patient_scan_count_histogram':dict(collections.Counter(collections.Counter(c['patient_id'] for c in cohort).values())),'unique_note_and_volume':True,'Indications':'identity crosscheck only; never used for labels or cohort selection','geometry_metadata':geom})
# Fixed technical sample: lexicographic first and last volume in each manufacturer stratum, capped at 6 in round-robin order.
groups=collections.defaultdict(list)
for c in cohort:groups[c['metadata']['Manufacturer']].append(c['file'])
samples=[]
for ix in [0,-1]:
 for k in sorted(groups):
  if groups[k][ix] not in samples:samples.append(groups[k][ix])
samples=samples[:6]
write('technical_plan.frozen.json',{'created_utc':utc(),'sample_rule':'sorted manufacturers, lexicographic first then last scan per manufacturer, first 6 distinct; no label/prediction access for selection','samples':samples,'synthetic':'non-symmetric shape and asymmetric positional markers + known HU; reverse all axes IPL->SAR; no axis permutation','ctrate':'first 2 eligible rows sorted by reconstruction_id from actual ctrate_t0_dev manifest; cache exact equality and runtime exact equality; no performance evaluation','GPU':'DISABLED','future_GPU_numeric_tolerance':{'probabilities_atol':1e-5,'probabilities_rtol':1e-4,'CPU_reference':'same FP32 tensor and weights; before formal predictions'}})
# Copy frozen project implementation; imported code stays inside R.
src=E/'private/frozen_model_code/remcil/data';dst=R/'private/frozen_model_code/remcil/data';dst.mkdir(parents=True,exist_ok=True)
(dst.parent/'__init__.py').write_text('');(dst/'__init__.py').write_text('')
for n in ['volume_preprocess.py','volume_qc.py','qc_instrument.py']:shutil.copy2(src/n,dst/n)
shutil.copy2(PROJECT/'code/RE-MCIL/scripts/wp7_convert_ct.py',R/'evidence/wp7_convert_ct.reference.py')
shutil.copy2(src/'manifest_dataset.py',R/'evidence/manifest_dataset.reference.py')
write('preprocessing.frozen.json',{'created_utc':utc(),'upstream':'Zenodo release explicitly says ct-volume-preprocessing used; commit f466a9416c7de0fcd078623faf6944c2c5046e40','input_key':'ct','dtype':'int16','HU_range':[-1000,1000],'HU_already_rescaled':True,'origin_affine':'unavailable; do not invent affine','direction':'stored IPL; reverse axes 0,1,2 -> SAR','spacing':'use each metadata final_spacing; must equal published 0.8 mm; no extra spacing resample','geometry_gate':'exact metadata final shape + Extrema shape and IOP 1,0,0,0,1,0; quarantine exceptions','downstream':{'name':'body_iso','shape':[112,112,112],'isotropic_mm':None,'crop_to_body':True,'hu_floor':-1024,'body_threshold':-300,'body_margin_voxels':2,'interpolation':'torch trilinear align_corners=False float32','cache':'np.rint int16','runtime':'int16 -> float32 and channel only'},'QC':'original body box, orientation, air peak; advisory verdicts retained; undefined instrument or empty body blocks; CRC/hash/schema/geometry failures quarantine','source_hashes':{n:sha(dst/n) for n in ['volume_preprocess.py','volume_qc.py','qc_instrument.py']},'runtime_source_sha256':sha(src/'manifest_dataset.py'),'irreversible_domain_difference':'RAD upstream HU clipping [-1000,1000] and 0.8mm interpolation; cannot recover raw equivalence'})
# Exact 63 slots from original E/X identities; no RAD scores.
slots=[s for s in read(E/'private/model_slots.json') if s['key'] in ['mas','mas_lambda_0p5','mas_lambda_0p25','si','joint']]+read(X/'private/model_slots.json')
assert len(slots)==63 and len({s['slot_id'] for s in slots})==63
configs={(z['key'],z['seed']):z for z in read(E/'private/model_configurations.json')}
for s in slots:
 p=pathlib.Path(s['checkpoint']);st=stat(p);assert st['size']==s['checkpoint_stat']['bytes'] and st['mtime_ns']==s['checkpoint_stat']['mtime_ns'];s['R_current_stat']=st;s['R_source']='X' if s['key'] in ['si_low','ewc_high'] else 'E';s['R_GPU_status']='HELD_BY_USER';s['R_tensor_verification']='pending CPU checkpoint validation'
 if (s['key'],s['seed']) in configs and 'run' in configs[(s['key'],s['seed'])]['config']:s['R_model_config']=configs[(s['key'],s['seed'])]['config']['run']['model_config'];s['R_data_config']=configs[(s['key'],s['seed'])]['config']['data']
write('private/model_slots.catalog.json',slots)
selections=[]
for pool in [14,20]:
 orig=V/'private'/('selection_lock_pool'+str(pool)+'.json')
 # Locate by known E inherited byte identity if upstream filename differs.
 lock=read(E/f'private/pool{pool}_selection_lock.json')
 candidates=[V/f'outputs/pool{pool}_selection_lock.json'];assert sha(candidates[0])==sha(E/f'private/pool{pool}_selection_lock.json')
 assert candidates,('V2 original selection lock not found',pool)
 selections.extend({**row,'original_path':str(candidates[0]),'original_sha256':sha(candidates[0])} for row in lock['selections'] if row['criterion'] in ['max_mAP','constrained'] and row['epsilon']==0.02)
assert len(selections)==12
write('selection_mapping.frozen.json',selections)
thresholdfile=V/'outputs/A_thresholds_supplemented_pool20.csv';th=list(csv.DictReader(thresholdfile.open()));selected=[]
for key,seed in sorted({(s['key'],s['seed']) for s in slots if s['key']!='joint'}):
 for disease,anchor in [('Cardiomegaly','T0'),('Pleural Effusion','T2')]:
  for point in ['sensitivity90','youden']:
   rr=[t for t in th if t['key']==key and int(t['seed'])==seed and t['source']=='native_3d' and t['class_name']==disease and t['threshold_stage']==anchor and t['point']==point and t['role']=='first legal learning stage'];assert len(rr)==1,(key,seed,disease,point,len(rr));selected.append({**rr[0],'source_path':str(thresholdfile),'source_sha256':sha(thresholdfile),'unit':'CT volume; not CXR study max'})
assert len(selected)==60;csvwrite('outputs/internal_CT_thresholds.frozen.csv',selected)
write('evidence/asset_preparation.json',{'utc':utc(),'logical_slots':len(slots),'historical_distinct_tensor_hashes':len({s['model_tensor_sha256'] for s in slots}),'dedup_status':'provisional until structure + tensor verification','CT_thresholds':len(selected),'selection_rows':len(selections),'RAD_model_predictions_accessed':False,'CheXpert_results_previously_visible':True,'training_updates':0})
print(json.dumps({'inventory':inv,'geometry':geom,'support':support,'technical_samples':len(samples),'slots':len(slots),'thresholds':len(selected)},indent=2))
