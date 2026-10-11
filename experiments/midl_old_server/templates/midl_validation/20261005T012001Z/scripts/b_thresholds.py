from evaluate_a import *
from remcil.data.manifest_dataset import rows_from_records
from remcil.evaluation.artifacts import anonymous_id
from remcil.protocol import ProtocolSpec
ps=ProtocolSpec.from_dict(PROTO);mapping={};audits=[]
for stage in ['T0','T1','T2','T3']:
 f=P/'data/benchmark_v0.2.0/manifests'/f'mimic_{stage.lower()}_dev.parquet';df=pd.read_parquet(f);rows=rows_from_records(df.to_dict('records'),ps.global_classes);views={(str(x.patient_id),str(x.study_id),str(x.dicom_id)):x.selected_view for x in df.itertuples()};mapping[stage]={anonymous_id('native_2d',r.sample_key):{'study':r.study_id,'patient':r.patient_id,'view':views[(r.patient_id,r.study_id,r.dicom_id)]} for r in rows}
outputs=[];private=[]
for a in read(R/'asset_catalog.json')['assets']:
 for c in [0,1,6,10,14]:
  stage='Joint' if a['key']=='joint' else TAU[c];info=next(s for s in a['stages'] if s['stage']==stage)['predictions']['dev'];df=pd.read_parquet(info['path']);df=df[df.source=='native_2d'];mm=mapping['T3' if stage=='Joint' else stage];study={};unmatched=0;view_counts={};conflicts=[]
  for row in df.itertuples():
   if row.sample_id not in mm:unmatched+=1;continue
   meta=mm[row.sample_id];view_counts[str(meta['view'])]=view_counts.get(str(meta['view']),0)+1
   if str(meta['view']) not in ['AP','PA','frontal_ap','frontal_pa']:continue
   col=list(row.class_ids).index(c)
   if not row.valid_masks[col]:continue
   study.setdefault(meta['study'],[]).append((int(row.targets[col]),float(row.probabilities[col]),meta['patient']))
  yy=[];pp=[]
  for key,v in study.items():
   labels={x[0] for x in v};patients={x[2] for x in v}
   if len(labels)!=1 or len(patients)!=1:conflicts.append(key);continue
   yy.append(v[0][0]);pp.append(max(x[1] for x in v))
  reason='unmatched sample-to-study mapping' if unmatched else ('within-study label/patient conflict' if conflicts else ('no explicitly AP/PA mapped study' if not yy else ''))
  ts={'sensitivity90':None,'youden':None} if reason else thresholds(np.array(yy),np.array(pp))
  for point,t in ts.items():outputs.append({'key':a['key'],'seed':a['seed'],'class_id':c,'class_name':CLASSES[c],'stage_locked':stage,'point':point,'threshold':t,'unit':'frontal study max','studies':len(yy),'positive':sum(yy),'negative':len(yy)-sum(yy),'unmatched_images':unmatched,'conflicting_studies':len(conflicts),'reason':reason or ('no positive/negative' if t is None else '')})
  private.append({'run_id':a['run_id'],'class_id':c,'conflicts':conflicts,'view_counts':view_counts})
pd.DataFrame(outputs).to_csv(R/'outputs/B_internal_study_thresholds.csv',index=False);write(R/'private/B_internal_mapping_audit.json',private);write(R/'evidence/B_threshold_freeze.json',{'utc':utc(),'threshold_csv_sha256':sha(R/'outputs/B_internal_study_thresholds.csv'),'model_catalog_sha256':sha(R/'asset_catalog.json'),'plan_sha256':sha(R/'evaluation_plan.json'),'computed':sum(x['threshold'] is not None for x in outputs),'NA':sum(x['threshold'] is None for x in outputs),'validation_labels_not_used_for_thresholds':True});print('B thresholds',len(outputs),'NA',sum(x['threshold'] is None for x in outputs))
