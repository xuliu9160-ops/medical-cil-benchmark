from analysis_core import *
import zipfile

def main():
 start=time.monotonic();root=P/'data/CheXpert/raw/chexpertchestxrays-u20210408';gold=V/'private/chexpert_test_groundtruth.csv';assert sha(gold)=='307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0';labels=pd.read_csv(gold);assert len(labels)==500
 inventory=[];possible=[]
 for p in sorted(root.iterdir()):
  row={'name':p.name,'bytes':p.stat().st_size,'mtime_ns':p.stat().st_mtime_ns}
  if p.suffix.lower()=='.zip':
   with zipfile.ZipFile(p) as z:
    names=z.namelist();hit=[n for n in names if '/test/' in ('/'+n.lower()) or 'chexpert_test' in n.lower()];row.update(entries=len(names),test_entries=len(hit));possible.extend({'archive':str(p),'member':n} for n in hit if n.lower().endswith(('.jpg','.png','.jpeg')))
  elif p.is_dir() and 'test' in p.name.lower():possible.extend({'path':str(q)} for q in p.rglob('*') if q.suffix.lower() in ['.jpg','.jpeg','.png'])
  inventory.append(row)
 write(R/'private/B2_test_candidate_paths.json',possible)
 write(R/'outputs/B2_asset_audit.json',{'utc':utc(),'directed_root':str(root),'inventory':inventory,'labels_rows':500,'labels_sha256':sha(gold),'located_test_image_candidates':len(possible),'covered_official_test_studies':0 if not possible else None,'status':'WAITING_ASSET' if not possible else 'ASSET_CANDIDATES_NEED_FROZEN_JOIN','missing':'independent test images for 500 official Study keys with AP/PA metadata' if not possible else None,'no_credentials_or_restricted_download':True,'restore_command':f'bash {R}/COMMANDS.sh external-check','test_plan_slots':111,'incremental_stage_slots':108,'Joint_endpoint_slots':3,'unknown_labels':'exclude -1/blank; never turn negative','classes':['Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion','Consolidation']})
 records=[q for q in read(V/'private/B_validation_records.json') if q['frontal'] and len(q['zip_members'])==1];index=read(V/'private/B_input_index.json');studies=index['study_order'];indices=[[i for i,q in enumerate(records) if q['study']==s] for s in studies];pats=np.array([next(q['patient'] for q in records if q['study']==s) for s in studies]);pop=np.unique(pats);assert len(records)==202 and len(studies)==len(pop)==200
 cost=pd.read_csv(V/'outputs/B_inference_cost.csv');assert len(cost)==111
 w=np.random.default_rng(rngseed('271828:B2:validation')).multinomial(len(pop),np.full(len(pop),1/len(pop)),size=10000).astype(float);out=[];inputs=[]
 for seed in [2027,2028,2029]:
  cache={}
  for key in ['mas','mas_lambda_0p5','mas_lambda_0p25']:
   stagevalues=[];pointvalues=[];oldunit=None
   for stage in ['T0','T3']:
    cc=cost[(cost.key==key)&(cost.seed==seed)&(cost.stage==stage)].iloc[0];file=V/'private/B_score_cache'/f'{cc.model_hash}_{cc.input_hash}.npy';image=np.load(file).astype(float);score=np.stack([image[ix].max(axis=0) for ix in indices]);yy=[];mask=[]
    for ix in indices:
     vals={records[i]['targets'][1] for i in ix if records[i]['mask'][1]};assert len(vals)<=1;yy.append(next(iter(vals)) if vals else 0);mask.append(bool(vals))
    y=np.asarray(yy);mm=np.asarray(mask);u={'y':y[mm],'p':score[mm,1],'z':score[mm,1],'patients':pats[mm],'ids':np.asarray(studies)[mm]}
    if oldunit is not None:paired(oldunit,u)
    else:oldunit=u
    stagevalues.append(weighted(u,w,pop)[:,1]);pointvalues.append(metrics(u['y'],u['z'])['AUROC']);inputs.append({'key':key,'seed':seed,'stage':stage,'cache_path':str(file),'sha256':sha(file),'model_hash':cc.model_hash,'input_hash':cc.input_hash})
   cache[key]={'draws':stagevalues[1]-stagevalues[0],'point':pointvalues[1]-pointvalues[0],'positive':int(u['y'].sum()),'negative':int((1-u['y']).sum()),'patients':len(np.unique(u['patients']))}
  for key in ['mas_lambda_0p5','mas_lambda_0p25']:
   a,b=cache[key],cache['mas'];out.append({'key':key,'reference':'mas','seed':seed,'subset':'validation','class_name':'Cardiomegaly','source':'CXR','contrast':'low minus reference in (AUROC_T3-AUROC_T0)','estimate':a['point']-b['point'],**ci(a['draws']-b['draws']),'positive':a['positive'],'negative':a['negative'],'patients':a['patients'],'unit':'study_max_frontal','direction':'worse' if a['point']<b['point'] else 'better_or_equal'})
 pd.DataFrame(out).to_csv(R/'outputs/B2_MAS_paired_CI.csv',index=False);write(R/'evidence/B2_validation_cache_inputs.json',inputs)
 write(R/'outputs/B2_completion.json',{'status':'COMPLETE_VALIDATION_TEST_WAITING_ASSET' if not possible else 'COMPLETE_VALIDATION_TEST_NEEDS_ASSET_JOIN','validation_paired_comparisons':6,'repeats':10000,'inference_new':0,'validation_reused_slots':111,'test_status':'WAITING_ASSET' if not possible else 'PENDING_ASSET_JOIN','test_labels':500,'test_images_found':len(possible),'seconds':time.monotonic()-start,'utc':utc(),'not_double_source_Fws':True})
 print('B2 validation paired CI complete; test candidates',len(possible),flush=True)
if __name__=='__main__':main()
