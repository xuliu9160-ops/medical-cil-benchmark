from common import *
import fcntl,traceback

def main():
 lock=open(OUTPUT_ROOT/'outputs/fit.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if read(OUTPUT_ROOT/'completion.json')['status']=='COMPLETE':return
 assert not (OUTPUT_ROOT/'outputs/started.json').exists(),'Do not silently restart interrupted optimizer work; inspect saved ledger'
 f=read(OUTPUT_ROOT/'freeze.json');assert sha(OUTPUT_ROOT/'freeze.json')==read(OUTPUT_ROOT/'freeze.sha256.json')['sha256']
 for rel,h in f['code_sha256'].items():assert sha(OUTPUT_ROOT/rel)==h
 assert all(x['passed'] for x in read(OUTPUT_ROOT/'evidence/baseline_checks.json'));assert read(OUTPUT_ROOT/'evidence/semantic_checks.json')['passed']
 start=time.monotonic();write(OUTPUT_ROOT/'outputs/started.json',dict(utc=utc(),code_sha256=sha(__file__),freeze_sha256=sha(OUTPUT_ROOT/'freeze.json')))
 X=features();previous=None;fit_diags=[];stage_costs=[];checks=[];all_metrics={};attempted=0
 for stage in STAGES:
  stage_start=time.monotonic();J=INTRO[stage];n=max(J)+1;prev=min(J)
  original=np.load(SOURCE_ROOT/f'outputs/heads/dino/{stage}_B_head.npz')['theta'];assert original.shape==(n,769)
  theta=np.repeat(original[None,:,:],2,axis=0)
  if previous is not None:theta[:,:prev]=previous
  for c in J:
   if c in SHARED:theta[:,c]=0.
  prep_start=time.monotonic();train={};M={};shares={}
  for source in SOURCES:
   lab=labels(stage,source,'train');assert not lab['mask'][:,[c for c in range(18) if c not in J]].any();M[source]=int(lab['mask'][:,J].sum());assert M[source]>0
   train[source]=(X[lab['idx']],lab['y'],lab['mask']);shares[source]=.5/M[source]
  prep_seconds=time.monotonic()-prep_start
  for c in J:
   if c not in SHARED:continue
   q={s:shares[s]*int(train[s][2][:,c].sum()) for s in SOURCES};assert min(q.values())>0
   for si,source in enumerate(SOURCES):
    h,y,mask=train[source];a=shares[source];z,yy,w=row_data(h,y[:,c],mask[:,c],a,q[source]);attempted+=1;assert attempted<=10
    write(OUTPUT_ROOT/'outputs/fit_ledger.json',dict(attempted=attempted,completed=len(fit_diags),active=dict(stage=stage,class_id=c,source=source),max_rows=10))
    row,d=bce_fit(z,yy,w,1.0)
    d.update(stage=stage,class_id=c,class_name=CLASS_NAMES[c],source=source,M_s=M[source],a_on_legal=a,q_sc=q[source],q_c=sum(q.values()),source_weight_when_constrained=q[source]/sum(q.values()),valid=len(yy),positive=int(yy.sum()),negative=len(yy)-int(yy.sum()),lambda_value=1.,initialization='zero',mask_sha256=arrhash(mask[:,c]),row_sha256=arrhash(row) if row is not None else None)
    fit_diags.append(d);write(OUTPUT_ROOT/'outputs/fit_diagnostics.json',fit_diags)
    if row is None or not d['accepted']:raise RuntimeError('D-BS row unaccepted: '+str(d))
    theta[si,c]=row;save_np(OUTPUT_ROOT/f'outputs/rows/{stage}_c{c}_{source}.npz',theta=row)
    print('ROW_DONE',stage,c,source,'grad',d['grad_inf'],'iters',d['iterations'],'seconds',d['seconds'],flush=True)
  del train
  ctonly=[]
  for c in range(n):
   if c not in SHARED:
    assert np.array_equal(theta[0,c],original[c]) and np.array_equal(theta[1,c],original[c]);ctonly.append(dict(class_id=c,original_sha256=arrhash(original[c]),copied_sha256=arrhash(theta[1,c])))
  if previous is not None:assert np.array_equal(previous,theta[:,:prev])
  rows,row_map=compact(theta,SHARED);save_np(OUTPUT_ROOT/f'outputs/heads/{stage}_compact.npz',rows=rows,row_map=row_map);save_np(OUTPUT_ROOT/f'outputs/heads/{stage}_head.npz',theta=theta)
  reader=FixedReadout.load(OUTPUT_ROOT/f'outputs/heads/{stage}_compact.npz');assert sum(p.numel() for p in reader.parameters())==(n+sum(c<n for c in SHARED))*769
  eval_start=time.monotonic();m,scores=evaluate(theta,X,stage);eval_seconds=time.monotonic()-eval_start
  save_np(OUTPUT_ROOT/f'outputs/scores/{stage}_dev.npz',**scores);write(OUTPUT_ROOT/f'outputs/metrics/{stage}.json',m);all_metrics[stage]=m
  validation_start=time.monotonic();route=[];retained=[]
  for si,source in enumerate(SOURCES):
   lab=labels(stage,source,'dev');h=torch.from_numpy(np.asarray(X[lab['idx']],dtype=np.float64));routed=reader(h,source).numpy();err=float(np.max(np.abs(routed-scores[source])));assert np.allclose(routed,scores[source],atol=1e-12,rtol=1e-12);route.append(dict(source=source,max_abs=err))
   if previous is not None:
    oldstage=STAGES[STAGES.index(stage)-1];oldlab=labels(oldstage,source,'dev');assert np.array_equal(lab['idx'],oldlab['idx']);assert np.array_equal(lab['mask'][:,:prev],oldlab['mask'][:,:prev]);assert np.array_equal(lab['y'][:,:prev],oldlab['y'][:,:prev])
    oldsc=np.load(OUTPUT_ROOT/f'outputs/scores/{oldstage}_dev.npz')[source];drift=float(np.max(np.abs(scores[source][:,:prev]-oldsc)));assert np.allclose(scores[source][:,:prev],oldsc,atol=1e-12,rtol=1e-12)
    oldmet=all_metrics[oldstage];maxdelta=0.
    for r in m['details']:
     if r['source']!=source or r['class_id']>=prev:continue
     oldr=next(x for x in oldmet['details'] if x['source']==source and x['class_id']==r['class_id'])
     for key in ['AP','AUROC']:
      if r[key] is None:assert oldr[key] is None
      else:maxdelta=max(maxdelta,abs(r[key]-oldr[key]));assert abs(r[key]-oldr[key])<=1e-8
    retained.append(dict(source=source,old_score_max_abs=drift,old_metric_max_difference=maxdelta))
  checks.append(dict(stage=stage,CT_only=ctonly,old_rows_sha256=arrhash(previous) if previous is not None else None,retained_rows_sha256=arrhash(theta[:,:prev]) if previous is not None else None,routing_reload=route,old_scores=retained,parameter_count=sum(p.numel() for p in reader.parameters())))
  stage_costs.append(dict(stage=stage,feature_index_and_label_read_seconds=prep_seconds,fit_seconds=sum(d['seconds'] for d in fit_diags if d['stage']==stage),evaluation_seconds=eval_seconds,validation_seconds=time.monotonic()-validation_start,total_stage_seconds=time.monotonic()-stage_start,peak_rss_kib_through_stage=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
  previous=theta.copy();write(OUTPUT_ROOT/'outputs/stage_checks.json',checks);write(OUTPUT_ROOT/'outputs/stage_costs.json',stage_costs);write(OUTPUT_ROOT/'completion.json',dict(status='IN_PROGRESS',utc=utc(),stage_completed=stage,rows_completed=len(fit_diags),required_rows=10))
 assert attempted==len(fit_diags)==10;assert not torch.cuda.is_initialized()
 hstart=time.monotonic()
 for rel,h in f['source_asset_sha256'].items():assert sha(SOURCE_ROOT/rel)==h,rel
 hash_after=time.monotonic()-hstart
 write(OUTPUT_ROOT/'evidence/final_asset_check.json',dict(passed=True,seconds=hash_after,utc=utc(),all_frozen_source_assets_unchanged=True,torch_cuda_initialized=False))
 write(OUTPUT_ROOT/'outputs/fit_ledger.json',dict(attempted=10,completed=10,active=None,max_rows=10))
 write(OUTPUT_ROOT/'outputs/compute_cost.json',dict(utc=utc(),total_seconds=time.monotonic()-start,fit_10_rows_seconds=sum(d['seconds'] for d in fit_diags),stage_costs=stage_costs,post_hash_seconds=hash_after,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,backbone_forward=0,backbone_backward=0,gpu_compute=0,features_copied_bytes=0))
 write(OUTPUT_ROOT/'completion.json',dict(status='COMPLETE',utc=utc(),setting='D-BS',stages_completed=STAGES,rows_completed=10,required_rows=10,all_converged=True,max_grad_inf=max(d['grad_inf'] for d in fit_diags),backbone_forward=0,backbone_backward=0,gpu_compute=0,freeze_sha256=sha(OUTPUT_ROOT/'freeze.json')))
 print('D_BS_COMPLETE',flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  write(OUTPUT_ROOT/'outputs/failure.json',dict(utc=utc(),error=repr(e),traceback=traceback.format_exc()));write(OUTPUT_ROOT/'completion.json',dict(status='UNACCEPTED',utc=utc(),error=repr(e)));raise
