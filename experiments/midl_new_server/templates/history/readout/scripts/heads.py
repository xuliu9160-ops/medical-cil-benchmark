from common import *
import fcntl,traceback
from readout import compact,FixedReadout
from torch.nn.functional import softplus

def bce_fit(z,y,w,lam):
 start=time.monotonic();theta=torch.zeros(z.shape[1],dtype=torch.float64,requires_grad=True)
 if int(y.sum()) in [0,len(y)]:return None,dict(accepted=False,reason='single_label_unregularized_bias_no_finite_optimum',seconds=time.monotonic()-start)
 opt=torch.optim.LBFGS([theta],lr=1.,max_iter=300,max_eval=900,tolerance_grad=1e-5,tolerance_change=0.,history_size=100,line_search_fn='strong_wolfe')
 calls=0
 def closure():
  nonlocal calls
  calls+=1
  with torch.no_grad():
   t=z@theta;loss=(w*(softplus(t)-y*t)).sum()+lam*theta[:-1].square().sum()
   g=z.T@(w*(t.sigmoid()-y));g[:-1]+=2*lam*theta[:-1];theta.grad=g
  if not bool(torch.isfinite(loss) and torch.isfinite(g).all()):raise FloatingPointError('nonfinite BCE')
  return loss
 segments=[]
 for _ in range(2):
  before=opt.state.get(theta,{}).get('n_iter',0);a=time.monotonic();opt.step(closure);loss=closure();grad=float(theta.grad.abs().max())
  segments.append(dict(seconds=time.monotonic()-a,iterations=int(opt.state[theta]['n_iter']-before),grad_inf=grad))
  if grad<=1e-5:break
 return theta.detach().numpy().copy(),dict(accepted=grad<=1e-5,grad_inf=grad,objective=float(loss),segments=segments,evaluations=calls,iterations=int(opt.state[theta]['n_iter']),seconds=time.monotonic()-start)

def ridge_fit(G,b,lam):
 t=time.monotonic();A=G.clone();A.diagonal()[:-1]+=lam
 L,info=torch.linalg.cholesky_ex(A);assert int(info)==0,'Cholesky failed: no jitter permitted'
 theta=torch.cholesky_solve(b[:,None],L)[:,0];res=float(torch.linalg.vector_norm(A@theta-b)/torch.linalg.vector_norm(b).clamp_min(1e-30));assert res<=1e-8 and torch.isfinite(theta).all()
 eig=torch.linalg.eigvalsh(A);cond=float(eig[-1]/eig[0]);assert eig[0]>0
 return theta.numpy(),dict(accepted=True,relative_residual=res,condition_number=cond,min_eigenvalue=float(eig[0]),seconds=time.monotonic()-t)

class StageData:
 def __init__(self,arm,stage,X):
  self.stage=stage;self.J=read(R/'freeze.json')['introduced'][stage];self.sources={};self.grams={};self.gram_seconds=0.;self.target_seconds=0.
  for s in SOURCES:
   lab=train_labels(stage,s);mask=lab['mask'];assert not mask[:,[c for c in range(18) if c not in self.J]].any()
   M=int(mask[:,self.J].sum());assert M>0
   h=np.asarray(X[lab['idx']],dtype=np.float64);z=torch.from_numpy(np.column_stack([h,np.ones(len(h))]));self.sources[s]=(z,torch.from_numpy(lab['y'].astype(np.float64)),mask,.5/M)
 def parts(self,c):
  assert c in self.J;parts=[]
  for s,(z,y,m,a) in self.sources.items():
   keep=m[:,c];n=int(keep.sum())
   if not n:continue
   zz=z[torch.from_numpy(keep)];yy=y[torch.from_numpy(keep),c];parts.append((s,zz,yy,a,n*a,arrhash(keep)))
  assert parts
  if c in SHARED:assert len(parts)==2
  else:assert len(parts)==1 and parts[0][0]==SOURCES[1]
  return parts
 def bce_data(self,c):
  parts=self.parts(c);q=sum(p[4] for p in parts);z=torch.cat([p[1] for p in parts]);y=torch.cat([p[2] for p in parts]);w=torch.cat([torch.full((len(p[2]),),p[3]/q,dtype=torch.float64) for p in parts]);assert abs(float(w.sum())-1)<1e-12;return z,y,w
 def ridge_data(self,c):
  parts=self.parts(c);out=[]
  for s,z,y,a,q,key in parts:
   k=(s,key)
   if k not in self.grams:
    t=time.monotonic();self.grams[k]=z.T@z;self.gram_seconds+=time.monotonic()-t
   t=time.monotonic();b=z.T@y;self.target_seconds+=time.monotonic()-t
   out.append((s,self.grams[k]*a,b*a,q))
  return out

def evaluate(arm,stage,theta,X,method,path):
 start=time.monotonic();scores={}
 for si,s in enumerate(SOURCES):
  lab=dev_labels(stage,s);z=np.column_stack([X[lab['idx']].astype(np.float64),np.ones(len(lab['idx']))]);w=theta[si] if method=='S' else theta;scores[s]=z@w.T
 metrics=report_metrics(scores,stage);metrics['seconds']=time.monotonic()-start
 if path:
  write(path.with_suffix('.json'),metrics);npwrite(path.with_suffix('.npz'),**scores)
 return metrics,scores

def select(candidates):
 best=None
 for c in candidates:
  if c['metrics'] is None:continue
  if best is None:best=c;continue
  a,b=c['metrics']['macro'],best['metrics']['macro']
  if a['AP']>b['AP']+1e-6 or (abs(a['AP']-b['AP'])<=1e-6 and (a['AUROC']>b['AUROC'] or (a['AUROC']==b['AUROC'] and c['lambda']>best['lambda']))):best=c
 assert best is not None;return best

def main(arm):
 runtime();root=R/f'outputs/heads/{arm}';root.mkdir(parents=True,exist_ok=True);lock=open(root/'worker.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (root/'complete.json').exists():return
 assert not (root/'started.json').exists(),'Interrupted fitting must inspect preserved state; do not silently repeat candidates'
 assert read(R/f'outputs/features/{arm}/native_head_check.json')['passed'];assert read(R/'evidence/semantic_checks.json')['passed']
 freeze=read(R/'freeze.json');assert sha(R/'freeze.json')==read(R/'freeze.sha256.json')['sha256']
 write(root/'started.json',dict(utc=utc(),code_sha256=sha(__file__),freeze_sha256=sha(R/'freeze.json')))
 start=time.monotonic();X=feature_matrix(arm);grid=freeze['lambda_grid'];chosen={};models={};results={};costs=[];diags=[];oldcheck=[];all_candidates={};accepted={'B':True,'R':True,'S':True}
 for stage in STAGES:
  t=time.monotonic();data=StageData(arm,stage,X);buildsecs=time.monotonic()-t;J=data.J;prev=len(freeze['introduced']['T0']) if stage=='T1' else (10 if stage=='T2' else 14 if stage=='T3' else 0)
  n=prev+len(J);ridgeparts={c:data.ridge_data(c) for c in J}
  costs.append(dict(stage=stage,operation='feature_index_and_stage_labels',seconds=buildsecs))
  costs.append(dict(stage=stage,operation='per_mask_Gram_and_rhs',seconds=data.gram_seconds+data.target_seconds,unique_grams=len(data.grams),gram_seconds=data.gram_seconds,rhs_seconds=data.target_seconds))
  for method in ['B','R']:
   candidates=[]
   for lam in grid if stage=='T0' else [chosen[method]['lambda']]:
    stamp=time.monotonic();theta=np.zeros((n,769));theta[:prev]=models[method] if prev else theta[:0];detail=[];valid=True
    for c in J:
     if method=='B':
      z,y,w=data.bce_data(c);row,d=bce_fit(z,y,w,lam)
     else:
      parts=ridgeparts[c];q=sum(p[3] for p in parts);G=sum(p[1] for p in parts)/q;b=sum(p[2] for p in parts)/q;row,d=ridge_fit(G,b,lam)
     d.update(stage=stage,method=method,lambda_value=lam,class_id=c);detail.append(d)
     if row is None:valid=False
     else:theta[c]=row
     valid=valid and d['accepted'];print(arm,stage,method,lam,c,'accepted',d['accepted'],'seconds',round(d['seconds'],3),flush=True)
    fitsecs=time.monotonic()-stamp
    prefix=root/f'{stage}_{method}_L{grid.index(lam) if lam in grid else 0}'
    npwrite(pathlib.Path(str(prefix)+'_head.npz'),theta=theta);write(pathlib.Path(str(prefix)+'_fit.json'),detail)
    metrics,scores=evaluate(arm,stage,theta,X,method,pathlib.Path(str(prefix)+'_dev'))
    candidate=dict(lambda_value=lam,**{'lambda':lam},accepted=valid,metrics=metrics,fit_seconds=fitsecs,head_sha256=arrhash(theta),head_path=str(pathlib.Path(str(prefix)+'_head.npz').relative_to(R)))
    candidates.append(candidate);diags.extend(detail);costs.append(dict(stage=stage,method=method,lambda_value=lam,operation='fit',seconds=fitsecs));costs.append(dict(stage=stage,method=method,lambda_value=lam,operation='evaluation',seconds=metrics['seconds']))
   selected=select(candidates) if stage=='T0' else candidates[0]
   if stage=='T0':chosen[method]=selected
   models[method]=np.load(R/selected['head_path'])['theta'];results[f'{stage}_{method}']=selected['metrics'];accepted[method]&=selected['accepted'];all_candidates[f'{stage}_{method}']=candidates
  if stage=='T0':
   selection=dict(utc=utc(),arm=arm,rule=freeze['selection'],candidates=all_candidates,chosen={m:dict(lambda_value=c['lambda'],head_sha256=c['head_sha256'],accepted=c['accepted']) for m,c in chosen.items()},freeze_sha256=sha(R/'freeze.json'))
   write(root/'head_selection.json',selection);write(root/'head_selection.sha256.json',dict(sha256=sha(root/'head_selection.json')))
  else:assert sha(root/'head_selection.json')==read(root/'head_selection.sha256.json')['sha256']
  # Source-routed ridge: shared classes get two rows; CT-only rows are byte-exact copies of R.
  lam=chosen['R']['lambda'];theta=np.repeat(models['R'][None,:,:],2,axis=0)
  if prev:theta[:,:prev]=models['S']
  ss=time.monotonic();detail=[]
  for c in J:
   if c in SHARED:
    for s,G,b,q in ridgeparts[c]:
     row,d=ridge_fit(G/q,b/q,lam);theta[SOURCES.index(s),c]=row;d.update(stage=stage,method='S',source=s,class_id=c,lambda_value=lam);detail.append(d)
   else:
    for si in range(2):assert np.array_equal(theta[si,c],models['R'][c])
  costs.append(dict(stage=stage,method='S',operation='fit_shared_rows_CT_only_reused',seconds=time.monotonic()-ss));diags.extend(detail)
  models['S']=theta;metrics,scores=evaluate(arm,stage,theta,X,'S',root/f'{stage}_S_dev');results[f'{stage}_S']=metrics;costs.append(dict(stage=stage,method='S',operation='evaluation',seconds=metrics['seconds']))
  for method in ['B','R','S']:
   npwrite(root/f'{stage}_{method}_head.npz',theta=models[method]);write(root/f'{stage}_{method}_metrics.json',results[f'{stage}_{method}'])
   compact_rows,row_map=compact(models[method],SHARED);npwrite(root/f'{stage}_{method}_compact.npz',rows=compact_rows,row_map=row_map)
   reader=FixedReadout(compact_rows,row_map)
   assert sum(p.numel() for p in reader.parameters())==(n+sum(c<n for c in SHARED) if method=='S' else n)*769
   for si,source in enumerate(SOURCES):
    h=torch.from_numpy(np.asarray(X[dev_labels(stage,source)['idx'][:8]],dtype=np.float64));expected=np.column_stack([h.numpy(),np.ones(len(h))])@(models[method][si] if method=='S' else models[method]).T
    assert np.allclose(reader(h,source).numpy(),expected,atol=1e-12,rtol=1e-12)
   if prev:
    old=np.load(root/f'{STAGES[STAGES.index(stage)-1]}_{method}_head.npz')['theta'];new=models[method][:,:prev] if method=='S' else models[method][:prev];assert np.array_equal(old,new)
    drifts=[]
    for si,s in enumerate(SOURCES):
     lab=dev_labels('T0',s);z=np.column_stack([X[lab['idx'][:32]].astype(np.float64),np.ones(min(32,len(lab['idx'])))]);a=old[si] if method=='S' else old;b=new[si] if method=='S' else new;drift=float(np.max(np.abs(z@a.T-z@b.T)));assert drift==0;drifts.append(drift)
    oldcheck.append(dict(stage=stage,method=method,old_sha256=arrhash(old),retained_sha256=arrhash(new),score_max_drift=drifts))
  for item in costs:
   if item['stage']==stage:
    item.setdefault('process_peak_rss_kib_through_stage',resource.getrusage(resource.RUSAGE_SELF).ru_maxrss);item.setdefault('incremental_gpu_bytes',0)
  write(root/'progress.json',dict(utc=utc(),stage_completed=stage,accepted=accepted));write(root/'costs.json',costs);write(root/'fit_diagnostics.json',diags);write(root/'old_row_checks.json',oldcheck);write(root/'all_candidates.json',all_candidates)
  del data,ridgeparts
 write(root/'complete.json',dict(status='COMPLETE' if all(accepted.values()) else 'UNACCEPTED',utc=utc(),arm=arm,settings_completed=3,accepted=accepted,seconds=time.monotonic()-start,max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,head_parameters_shared=18*769,head_parameters_source_routed=23*769,extra_parameters=5*769,stored_S_note='compact deployable checkpoint contains exactly 23 rows; dense intermediate arrays retained for audit',freeze_sha256=sha(R/'freeze.json'),selection_sha256=sha(root/'head_selection.json')))
 print('HEADS_COMPLETE',arm,flush=True)
if __name__=='__main__':
 try:main(sys.argv[1])
 except BaseException as e:
  write(R/f'outputs/heads/{sys.argv[1]}/failure_{int(time.time())}.json',dict(utc=utc(),error=repr(e),traceback=traceback.format_exc()));raise
