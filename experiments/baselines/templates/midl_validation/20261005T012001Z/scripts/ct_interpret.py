from common import *
import yaml,numpy as np
private=read(R/'private/ct_six_records.json');d=read(R/'outputs/D_six_records.json');classes=read(P/'data/benchmark_v0.2.0/protocol.json')['global_classes'];mapping=yaml.safe_load((R/'private/ct_label_mapping.yaml').read_text())['ct_rate']['silver_labels']['class_renames'];summary=[]
for x,pub in zip(private,d['records']):
 matched=[a for rows in x['csv'].values() for a in rows];comparisons=[]
 for hit in matched:
  values={mapping.get(k,k):v for k,v in hit['row'].items() if k!='VolumeName'};target=[int(float(values[c])) if values.get(c) in ['0','1','0.0','1.0'] else 0 for c in classes];mask=[values.get(c) in ['0','1','0.0','1.0'] for c in classes];observed=x['manifest_refs'][0];diff=[c for i,c in enumerate(classes) if mask[i]!=bool(int(observed['source_valid_label_mask'][i])) or (mask[i] and target[i]!=int(observed['global_target_vector'][i]))];comparisons.append({'physical_line':hit['physical_line'],'diff_to_v020':diff,'observed':sum(mask)})
 pub['csv_comparison']={'matches':len(comparisons),'all_observed':all(q['observed']==18 for q in comparisons),'difference_classes_to_v020':sorted(set(c for q in comparisons for c in q['diff_to_v020']))};x['csv_decoded_comparison']=comparisons
 full_scan=str(x['manifest_refs'][0]['scan_id']);expected=hashlib.sha256(('MD-MCIL-pilot-v1:native_3d:'+full_scan).encode()).hexdigest();pub['sample_id_formula_matches_cache_basename']=expected in Path(x['manifest_refs'][0]['processed_path']).name
 chain=[];qc=None;wp=None
 for name,hits in x['logs'].items():
  for n,hit in enumerate(hits):
   q=hit['record'];rec={'log':Path(name).name,'line':hit['line'],'within_log_order':n,'utc':q.get('utc'),'sample_id_matches':q.get('sample_id') in (None,expected),'pipeline':q.get('pipeline_code_sha256',q.get('pixel_pipeline_sha256')),'checksum':q.get('checksum',q.get('processed_checksum')),'later_hit_same_key_in_this_log':n<len(hits)-1,'status':q.get('status')}
   candidate=q.get('path') or q.get('processed_path')
   if candidate:
    root=Path('@CACHE_ROOT@/processed') if Path(name).name in ['ct_qc.jsonl','ctrate_convert_rows_repaired1.jsonl'] else Path('@CACHE_ROOT@/releases/benchmark_v0.1.1');cp=Path(candidate) if Path(candidate).is_absolute() else root/candidate;rec.update(resolved_exists=cp.is_file(),same_real_target_as_adopted_cache=cp.resolve()==Path(x['cache']['resolved']))
    x.setdefault('log_resolved_paths',[]).append({'log':name,'line':hit['line'],'configured_path':candidate,'resolved':str(cp.resolve()),'exists':cp.exists()})
   chain.append(rec)
   if Path(name).name=='ct_qc.jsonl':qc=q
   if Path(name).name=='ctrate_convert_rows_repaired1.jsonl':wp=q
 pub['log_chain']=chain;pub['qc_copies_WP7_not_independent_measurement']=bool(qc and wp and all(qc.get(k)==v for k,v in wp.items()));pub['consumed_duplicate_records_are_repeated_reads_not_overwrite_proof']=True
 # Full observed labels and private CSV line numbers are server-side only.
 pub.pop('labels',None);pub.pop('valid_mask',None)
 summary.append({'id':x['id'],'csv_differences_to_v020':pub['csv_comparison']['difference_classes_to_v020']})
for g in d['groups']:
 a,b=d['records'][2*(int(g['group'][1:])-1):2*int(g['group'][1:])];ar=a['raw'][0];br=b['raw'][0];g['stored_voxels_equal']=ar.get('stored')==br.get('stored');g['scaled_voxels_equal']=ar.get('scaled')==br.get('scaled');g['spatial_metadata_equal']=all(ar.get(k)==br.get(k) for k in ['affine','qform','sform','spacing','orientation']);g['earliest_proven_node']='current local source-media raw bytes already duplicate; current source-metadata CSV assigns distinct labels to full reconstruction keys';g['confirmed']='duplication predates new-server migration and subsequent factorial projection';g['not_established']=['historical acquisition time of duplicate bytes','upstream duplication origin','real-world patient identity','whether public upstream release has same defect','effect magnitude on metrics'];g['status']='COMPLETE_ROOT_CAUSE_UNDETERMINED'
d['status']='COMPLETE_ROOT_CAUSE_UNDETERMINED';d['scope']='six original records only; no repair or retraining';d['supervision_boundary']={'G1_T3_conflict':['Emphysema','Peribronchial Thickening'],'G1_Cardiomegaly':'not in T3 training mask','G2_G3':'differing classes are not supervised in T0','independence':'G1 train/dev content independence is limited; effect size unknown'};d['remaining_checks']=['exact in-memory replay unavailable until historical numerical dependency equality established','historical times cannot be inferred from current mtime alone'];write(R/'private/ct_six_records.json',private);write(R/'outputs/D_six_records.json',d);print(summary)
