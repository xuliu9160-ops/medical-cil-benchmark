from runtime import R,B,read,write,sha
import pyarrow.parquet as pq,hashlib,json
out=[]
cols=['source_dataset','native_dimension','patient_id','study_id','dicom_id','scan_id','reconstruction_id','raw_path','processed_path','benchmark_split','stage_id','selected_view','selected_reconstruction','qc_status','exclusion_reason','preprocessing_id','raw_checksum','processed_checksum']
vec=['global_target_vector','source_valid_label_mask','introduced_label_mask','train_supervision_mask','shared_class_mask']
for name in ['mimic_t0_train','ctrate_t0_train','mimic_t0_dev','ctrate_t0_dev']:
 values=[];paths=[]
 for release in ['benchmark_v0.1.1','benchmark_v0.2.0']:
  p=R/'data'/release/'manifests'/f'{name}.parquet';rows=pq.read_table(p).to_pylist();norm=[{**{c:r[c] for c in cols},**{c:('000000' if c=='train_supervision_mask' and r['exclusion_reason'] else r[c][:6]) for c in vec}} for r in rows]
  values.append(norm);paths.append(str(p))
 assert values[0]==values[1],name
 out.append({'cohort':name,'paths':paths,'file_sha256':[sha(p) for p in paths],'rows':len(values[0]),'semantic_sha256':hashlib.sha256(json.dumps(values[0],sort_keys=True).encode()).hexdigest(),'identical_order_case_pixel_T0_target_and_masks':True,'effective_mask_rule':'excluded rows have no training exposure; their raw mask fields remain archived unchanged','columns':cols,'vector_columns_prefix6':vec})
write(B/'evidence/T0_CROSS_PROTOCOL_SEMANTICS.json',{'status':'PASS','checks':out,'note':'Parquet file hashes differ because protocol metadata and future label ordering differ. All ordered T0 patient/sample/pixel and current supervised/evaluation values agree. Only T0 can cross protocols.'})
print('T0 semantic comparison PASS')
