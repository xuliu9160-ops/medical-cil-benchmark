from common import *
from heads import bce_fit,ridge_fit
runtime();g=torch.Generator().manual_seed(2027);zs=[];ys=[];ms=[]
for n in [13,9]:
 zs.append(torch.cat([torch.randn(n,4,generator=g,dtype=torch.float64),torch.ones(n,1,dtype=torch.float64)],1));ys.append((torch.rand(n,2,generator=g)>.5).double());ms.append(torch.rand(n,2,generator=g)>.3)
a=[.5/m.sum().item() for m in ms];theta=torch.randn(5,generator=g,dtype=torch.float64);lam=.01
for c in [0,1]:
 Gs=[];bs=[];qs=[];terms=[]
 for z,y,m,aa in zip(zs,ys,ms,a):
  keep=m[:,c];G=aa*z[keep].T@z[keep];b=aa*z[keep].T@y[keep,c];q=aa*int(keep.sum());ym=y.clone();ym[~m]=999
  assert torch.equal(b,aa*z[keep].T@ym[keep,c]);Gs.append(G);bs.append(b);qs.append(q)
  terms.append(aa*(z[keep]@theta-y[keep,c]).square().sum()+lam*q*theta[:-1].square().sum())
 shared=sum(aa*(z[m[:,c]]@theta-y[m[:,c],c]).square().sum() for z,y,m,aa in zip(zs,ys,ms,a))+lam*sum(qs)*theta[:-1].square().sum();assert torch.allclose(sum(terms),shared,atol=1e-12,rtol=1e-12)
 row,diag=ridge_fit(sum(Gs)/sum(qs),sum(bs)/sum(qs),lam);assert diag['accepted']
z=zs[0];y=ys[0][:,0];w=torch.full((len(y),),1/len(y),dtype=torch.float64);theta,bc=bce_fit(z,y,w,.01);assert bc['accepted']
# Verify analytic BCE gradient against autograd, including unpenalized bias.
t=torch.from_numpy(theta).requires_grad_();loss=(w*(torch.nn.functional.softplus(z@t)-y*(z@t))).sum()+.01*t[:-1].square().sum();loss.backward();analytic=z.T@(w*((z@t).sigmoid()-y));analytic[:-1]+=.02*t[:-1];assert torch.allclose(t.grad,analytic,atol=1e-12,rtol=1e-12)
# Check frozen later dev identities and old legal masks/targets are identical; no pixels.
for s in SOURCES:
 first=dev_labels('T0',s)
 for stage in STAGES[1:]:
  lab=dev_labels(stage,s);assert np.array_equal(first['idx'],lab['idx']);assert np.array_equal(first['y'][:,:6],lab['y'][:,:6]);assert np.array_equal(first['mask'][:,:6],lab['mask'][:,:6])
 for a0,a1,n in [('T1','T2',10),('T2','T3',14)]:
  x=dev_labels(a0,s);y=dev_labels(a1,s);assert np.array_equal(x['idx'],y['idx']);assert np.array_equal(x['y'][:,:n],y['y'][:,:n]);assert np.array_equal(x['mask'][:,:n],y['mask'][:,:n])
# Original continuous-score metric semantics: scores outside [0,1] and ties.
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc
score=torch.tensor([[-4.],[-4.],[3.],[7.]],dtype=torch.float64);target=torch.tensor([[0.],[1.],[0.],[1.]]);mask=torch.ones_like(target,dtype=torch.bool)
ap=compute_per_class_ap(score,target,mask)[0];au=compute_per_class_auroc(score,target,mask)[0];assert abs(ap.average_precision-.75)<1e-12 and abs(au.auroc-.625)<1e-12
write(R/'evidence/semantic_checks.json',dict(passed=True,utc=utc(),unknown_targets_ignored=True,source_constrained_equal_objective=True,ridge_residual=diag,bce_converged=bc,analytic_gradient_agrees=True,old_dev_identities_masks_targets_equal=True,raw_score_metrics=dict(AP=ap.average_precision,AUROC=au.auroc),implementation_hashes={str(p.relative_to(R)):sha(p) for p in (R/'scripts').glob('*.py')}))
print('SEMANTIC_CHECKS_PASS')
