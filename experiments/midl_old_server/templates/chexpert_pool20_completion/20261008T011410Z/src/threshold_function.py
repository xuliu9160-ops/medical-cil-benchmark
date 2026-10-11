import numpy as np
def thresholds(y,p):
 if not len(y) or not y.sum() or y.sum()==len(y) or not np.isfinite(p).all() or (p<0).any() or (p>1).any():return {'sensitivity90':None,'youden':None}
 candidates=np.r_[0,np.unique(p),np.nextafter(float(p.max()),np.inf)];order=np.argsort(p);sp=p[order];sy=y[order];cs=np.r_[0,np.cumsum(sy)];idx=np.searchsorted(sp,candidates,side='left');tp=sy.sum()-cs[idx];tn=idx-cs[idx];sens=tp/sy.sum();spec=tn/(len(y)-sy.sum());valid=np.flatnonzero(sens>=.90);i=valid[-1];j=sens+spec-1;ties=np.flatnonzero(np.abs(j-j.max())<=1e-12);best=max(ties,key=lambda k:(spec[k],candidates[k]));return {'sensitivity90':float(candidates[i]),'youden':float(candidates[best])}
