"""Exact bce_fit function copied from the prior accepted diagnostic; no old main imported."""
import time
import torch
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
