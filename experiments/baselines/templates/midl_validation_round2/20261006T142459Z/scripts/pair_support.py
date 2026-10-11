from analysis_core import *
lookup={(a['seed'],a['key']):a for a in catalog((R/'outputs/pool20_paired_CI.csv').exists())}
for pool in [14,20]:
 f=R/'outputs'/f'pool{pool}_paired_CI.csv'
 if not f.exists():continue
 rows=[]
 for pair in pd.read_csv(f,float_precision='round_trip').to_dict('records'):
  a=lookup[pair['seed'],pair['a']];b=lookup[pair['seed'],pair['b']];pops=populations(a,'test');metric=pair['metric']
  cells=[('native_2d',1)] if metric=='CM_CXR_delta' else CELLS if metric=='Fws' else [k for k,u in units(a,'T3','test').items() if len(u['y'])]
  for source,c in cells:
   stage=TAU[c] if metric!='mAP' else 'T3';u=units(a,stage,'test')[source,c];v=units(b,stage,'test')[source,c];paired(u,v);paired(units(a,'T3','test')[source,c],units(b,'T3','test')[source,c]);rows.append({'seed':pair['seed'],'a':pair['a'],'b':pair['b'],'metric':metric,'scope':pair['scope'],'source':source,'class_id':c,'class_name':CLASSES[c],'support_stage':stage,'positive_records':int(u['y'].sum()),'negative_records':int((1-u['y']).sum()),'observed_label_patients':len(np.unique(u['patients'])),'full_source_cohort_patients':len(pops[source]),'unit':'image_or_volume point metric; full-source patient clusters for sampling'})
 pd.DataFrame(rows).to_csv(R/'outputs'/f'pool{pool}_pair_support.csv',index=False)
p=R/'outputs/S_selection_frequencies.csv'
if p.exists():
 df=pd.read_csv(p);df['denominator']=np.where(df.fraction==1,1,500);df['frequency']=df['count']/df.denominator;df.to_csv(p,index=False)
metas=[]
for p in sorted((R/'private').glob('paired_draws_*.json')):
 metas.append({'name':p.stem,'metadata':read(p),'draws_sha256':sha(p.with_suffix('.npz'))})
write(R/'evidence/paired_draw_manifest.json',{'utc':utc(),'entries':metas,'raw_patient_draws_not_exported':True})
