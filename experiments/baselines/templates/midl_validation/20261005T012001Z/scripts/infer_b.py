from evaluate_a import *
import zipfile,io,time,gc,fcntl
import torch
from remcil.training.checkpoint import load_checkpoint,model_state_sha256
from remcil.protocol import ProtocolSpec
from remcil.data.manifest_dataset import decode_radiograph_uint8,Radiograph2DLoader

def wait_original_io():
 while True:
  s=read(P/'independent_runs/coordination_20260919/state.json')['jobs'];active=[k for k,v in s.items() if ('finaliz' in k or 'pack' in k) and v.get('status')=='RUNNING']
  if not active:return
  write(R/'outputs/B_status.json',{'status':'WAITING_RESOURCE','reason':'original finalizer has I/O priority','utc':utc()});time.sleep(30)
def main():
 lock=open(R/'B_inference.lock','a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);guard_writes();torch.set_num_threads(1);torch.use_deterministic_algorithms(True);start=time.monotonic();freeze=read(R/'evidence/B_threshold_freeze.json');assert freeze['threshold_csv_sha256']==sha(R/'outputs/B_internal_study_thresholds.csv');assert freeze['computed']>0
 records=[x for x in read(R/'private/B_validation_records.json') if x['frontal'] and len(x['zip_members'])==1];assert len(records)==202
 archive=P/'data/CheXpert/raw/chexpertchestxrays-u20210408/CheXpert-v1.0 batch 1 (validate & csv).zip';inputs=[];digests=[]
 with zipfile.ZipFile(archive) as z:
  for row in records:
   blob=z.read(row['zip_members'][0]);inputs.append(decode_radiograph_uint8(io.BytesIO(blob)));digests.append(hashlib.sha256(blob).hexdigest())
 x=np.stack(inputs);input_sha=hashlib.sha256(x.tobytes()).hexdigest();xx=(torch.from_numpy(x).unsqueeze(1).float()/255.-.5)/.25;studies=sorted({q['study'] for q in records});sidx={s:i for i,s in enumerate(studies)};targets=np.zeros((len(studies),5),int);masks=np.zeros_like(targets,bool);indices=[]
 for s in studies:
  rr=[(i,q) for i,q in enumerate(records) if q['study']==s];indices.append([i for i,_ in rr]);assert len({q['patient'] for _,q in rr})==1
  for c in range(5):
   ys={q['targets'][c] for _,q in rr if q['mask'][c]};assert len(ys)<=1
   if ys:targets[sidx[s],c]=ys.pop();masks[sidx[s],c]=True
 private={'input_sha256':input_sha,'image_hashes':digests,'study_order':studies,'image_to_study':[sidx[q['study']] for q in records]};write(R/'private/B_input_index.json',private)
 cols=[0,1,6,10,14];spec=ProtocolSpec.from_dict(PROTO);threshold_table=pd.read_csv(R/'outputs/B_internal_study_thresholds.csv',float_precision='round_trip');results=[];op=[];bins=[];cost=[];omitted=[];assets=read(R/'asset_catalog.json')['assets'];cache=R/'private/B_score_cache';cache.mkdir(exist_ok=True)
 for a in assets:
  for stage in a['stages']:
   wait_original_io();st=stage['stage'];ck=Path(stage['checkpoints'][0]['path']);tag=a['run_id']+'_'+st;write(R/'outputs/B_status.json',{'status':'RUNNING','current':tag,'completed_checkpoints':len(cost),'device':'CPU','threads':1,'utc':utc()});t=time.monotonic();loaded=load_checkpoint(ck,spec,expected_kind='canonical',expected_stage='T3' if st=='Joint' else st);model=loaded.model;mh=loaded.model_state_sha256;cachepath=cache/(mh+'_'+input_sha+'.npy');head=model.head.num_classes;model.eval()
   if cachepath.exists():probs=np.load(cachepath);cached=True
   else:
    batches=[]
    with torch.inference_mode():
     # Identical tensor/forward entry is checked once before bulk scores.
     if not cost:
      normal=Radiograph2DLoader()._normalise(x[0]);assert torch.equal(normal,xx[0]);a0=model(normal[None]);a1=model(xx[:1]);assert torch.allclose(a0,a1,rtol=1e-5,atol=1e-7);write(R/'evidence/B_model_forward_acceptance.json',{'status':'PASS','device':'CPU','precision':'float32','max_abs':float((a0-a1).abs().max()),'model_hash':mh})
     for i in range(0,len(xx),8):batches.append(model(xx[i:i+8]).sigmoid().cpu().numpy())
    probs=np.concatenate(batches);assert probs.shape==(202,head) and np.isfinite(probs).all();np.save(cachepath,probs);cached=False
   duration=time.monotonic()-t;cost.append({'key':a['key'],'seed':a['seed'],'stage':st,'checkpoint':str(ck),'model_hash':mh,'input_hash':input_sha,'cached':cached,'seconds':duration,'device':'CPU float32','threads':1,'GPU_used':False});del loaded,model;gc.collect()
   sp=np.stack([probs[ix].max(axis=0) for ix in indices]);ident={'key':a['key'],'seed':a['seed'],'stage':st,'subset':'validation','unit':'study_max_frontal'}
   patients=np.array([next(q['patient'] for q in records if q['study']==s) for s in studies]);pop=np.unique(patients);w=np.random.default_rng(314159).multinomial(len(pop),np.full(len(pop),1/len(pop)),size=1000);iw=w[:,np.searchsorted(pop,patients)]
   for local,c in enumerate(cols):
    base={**ident,'class_id':c,'class_name':CLASSES[c]}
    if c>=head:omitted.append({**base,'reason':'not yet introduced'});continue
    mask=masks[:,local];y=targets[mask,local];p=sp[mask,c];m=metrics(y,p);cal,bb=calibration(y,p);values=[]
    for weights in iw[:,mask]:
     pos=float(weights@y);neg=float(weights@(1-y))
     values.append([average_precision_score(y,p,sample_weight=weights) if pos else np.nan,roc_auc_score(y,p,sample_weight=weights) if pos and neg else np.nan])
    from bootstrap_a import ci
    values=np.array(values);results.append({**base,**m,**cal,**{'AP_'+k:v for k,v in ci(values[:,0]).items()},**{'AUROC_'+k:v for k,v in ci(values[:,1]).items()},'reference_standard':'physician validation labels'});bins.extend({**base,**q} for q in bb)
    for point in ['sensitivity90','youden']:
     q=threshold_table[(threshold_table.key==a['key'])&(threshold_table.seed==a['seed'])&(threshold_table.class_id==c)&(threshold_table.point==point)];assert len(q)==1;t0=q.iloc[0].threshold;reason=q.iloc[0].reason
     op.append({**base,'point':point,'threshold':None if pd.isna(t0) else float(t0),'threshold_source_stage':q.iloc[0].stage_locked,'threshold_unit':'internal MIMIC frontal study max',**({} if pd.isna(t0) else confusion(y,p,float(t0))),'reason':reason if pd.isna(t0) else ''})
   for name,rows in [('B_validation_metrics',results),('B_validation_operating_points',op),('B_validation_ECE_bins',bins),('B_inference_cost',cost),('B_unintroduced_NA',omitted)]:pd.DataFrame(rows).to_csv(R/'outputs'/f'{name}.csv',index=False)
   print('inferred',tag,round(duration,2),'seconds',flush=True)
 write(R/'outputs/B_status.json',{'status':'COMPLETE_VALIDATION_TEST_WAITING_ASSET','checkpoints':len(cost),'study_count':len(studies),'frontal_images':202,'threads':1,'GPU_used':False,'wall_seconds':time.monotonic()-start,'test_missing':'images; public physician CSV available','utc':utc()})
if __name__=='__main__':main()
