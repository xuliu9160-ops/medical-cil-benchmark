"""D-B/D-BS: existing heads only; shared fixed T0 test features once."""
from common import *
import numpy as np,torch,gc,resource
from remcil.training.checkpoint import load_checkpoint,model_state_sha256
from remcil.evaluation.predictions import SourcePredictions,StagePredictions
from remcil.evaluation.artifacts import save_predictions
from remcil.data.batch import BatchProvenance
def head(method,st):
 path=B/f'outputs/heads/dino/{st}_B_head.npz' if method=='D-B' else S/f'outputs/heads/{st}_head.npz'
 theta=np.load(path,allow_pickle=False)['theta'];assert theta.dtype==np.float64;return theta
def predict(features,theta,si):
 z=np.column_stack([features.astype(np.float64),np.ones(len(features))]);return z@(theta[si] if theta.ndim==3 else theta).T
def cpu_dev():
 os.environ['CUDA_VISIBLE_DEVICES']='';torch.set_num_threads(2);p=plan('D_s2027_T0');X=np.load(B/'outputs/features/dino/features.npy',mmap_mode='r');assert X.dtype==np.float32
 checks=[]
 for method in ['D-B','D-BS']:
  for st,n in zip(STAGES,[6,10,14,18]):
   theta=head(method,st);items=[]
   for si,source in enumerate(SOURCES):
    lab=np.load(B/f'outputs/labels/{st}_{source}_dev.npz');ids=read(B/f'outputs/identities/{st}_{source}_dev.json')
    scores=predict(X[lab['idx']],theta,si)
    prov=BatchProvenance(sample_id=tuple(x['sample'] for x in ids),patient_id=tuple(x['patient'] for x in ids),study_id=tuple('' for x in ids),source=tuple(source for x in ids),source_stage=tuple(st for x in ids),split=tuple('dev' for x in ids))
    items.append((source,SourcePredictions(source,torch.from_numpy(scores),torch.from_numpy(lab['y'][:,:n]),torch.from_numpy(lab['mask'][:,:n]),prov)))
   preds=StagePredictions(st,tuple(items));rows=save_predictions(preds,p.spec,runroot(method)/f'predictions/dev_{st}.parquet','dev')
   old=read(B/f'outputs/heads/dino/{st}_B_metrics.json' if method=='D-B' else S/f'outputs/metrics/{st}.json')['details'];err=0.
   for x in rows:
    y=next(t for t in old if (t['source'],t['class_id'])==(x['source'],x['class_id']))
    for k in ['AP','AUROC']:
     assert (x[k] is None)==(y[k] is None)
     if x[k] is not None:err=max(err,abs(x[k]-y[k]))
   assert err<=1e-8,(method,st,err)
   write(runroot(method)/f'metrics/dev_{st}_per_class.json',rows);checks.append(dict(method=method,stage=st,max_metric_error=err,head_sha256=sha(B/f'outputs/heads/dino/{st}_B_head.npz' if method=='D-B' else S/f'outputs/heads/{st}_head.npz')))
 write(N/'evidence/readout_dev.json',dict(status='PASS',checks=checks,refitted=False,feature_dtype='float32',readout_dtype='float64'))
def test():
 seal_check('D');verify_freeze();assert read(N/'evidence/readout_dev.json')['status']=='PASS';p=plan('D_s2027_T0');runtime(p)
 root=N/'outputs/readout_test_features';root.mkdir(parents=True,exist_ok=True);start=time.monotonic()
 provider=p.build_provider();provider.midl_test_authorized=True
 if not (root/'complete.json').exists():
  assert sha(P/'outputs/t0/dino/complete.pt')==read(B/'freeze.json')['checkpoints']['dino']['complete_sha256']
  q=load_checkpoint(P/'outputs/t0/dino/complete.pt',p.spec);model=q.model.cuda();model.eval();model.requires_grad_(False);before=model_state_sha256(model.state_dict())
  assert before=='5aed0bd195c36bad0f924f180ef5152792ea98000258b402b3d794cd032dc4e0'
  for source,loader in provider.eval_loaders('T3').items():
   if (root/f'{source}.json').exists():
    for rel,h in read(root/f'{source}.json')['files'].items():assert sha(root/rel)==h
    continue
   xs=[];ys=[];ms=[];samples=[];patients=[];studies=[]
   for batch in loader:
    with torch.inference_mode():h=model.forward_features(batch.x.cuda()).cpu().numpy()
    assert h.dtype==np.float32 and np.isfinite(h).all();xs.append(h);ys.append(batch.target.numpy());ms.append(batch.valid_label_mask.numpy());samples.extend(batch.provenance.sample_id);patients.extend(batch.provenance.patient_id);studies.extend(batch.provenance.study_id)
   arrays={'features':np.concatenate(xs),'targets':np.concatenate(ys),'mask':np.concatenate(ms),'sample_id':np.asarray(samples),'patient_id':np.asarray(patients),'study_id':np.asarray(studies)}
   path=root/f'{source}.npz';tmp=path.with_suffix('.partial')
   with tmp.open('wb') as f:np.savez(f,**arrays)
   tmp.replace(path);write(root/f'{source}.json',dict(files={path.name:sha(path)},rows=len(samples),dtype='float32',encoder_hash=before))
  assert model_state_sha256(model.state_dict())==before;provider.assert_quarantine_within_budget()
  write(root/'complete.json',dict(status='COMPLETE',utc=utc(),seconds=time.monotonic()-start,fixed_encoder=str(P/'outputs/t0/dino/complete.pt'),encoder_model_hash=before,feature_dtype='float32',peak_gpu_allocated=torch.cuda.max_memory_allocated()))
  del model,q;gc.collect();torch.cuda.empty_cache()
 for method in ['D-B','D-BS']:
  if (runroot(method)/'test_complete.json').exists():continue
  write(runroot(method)/'test_started.json',dict(utc=utc(),seal_sha256=sha(N/'outputs/seals/D.json')))
  for st,n in zip(STAGES,[6,10,14,18]):
   items=[];theta=head(method,st)
   for si,source in enumerate(SOURCES):
    z=np.load(root/f'{source}.npz',allow_pickle=False);scores=predict(z['features'],theta,si);nrows=len(scores)
    prov=BatchProvenance(sample_id=tuple(z['sample_id']),patient_id=tuple(z['patient_id']),study_id=tuple(z['study_id']),source=tuple([source]*nrows),source_stage=tuple([st]*nrows),split=tuple(['test']*nrows))
    items.append((source,SourcePredictions(source,torch.from_numpy(scores),torch.from_numpy(z['targets'][:,:n]),torch.from_numpy(z['mask'][:,:n]),prov)))
   rows=save_predictions(StagePredictions(st,tuple(items)),p.spec,runroot(method)/f'predictions/test_{st}.parquet','test');write(runroot(method)/f'metrics/test_{st}_per_class.json',rows)
  write(runroot(method)/'test_complete.json',dict(status='TEST_COMPLETE',utc=utc(),seed=2027,stages=STAGES,refit=False,readout_dtype='float64',shared_features=str(root)))
if __name__=='__main__':
 if sys.argv[1]=='dev':cpu_dev()
 elif sys.argv[1]=='test':test()
 else:raise ValueError(sys.argv)
