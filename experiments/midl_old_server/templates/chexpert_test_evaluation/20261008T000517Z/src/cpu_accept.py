import time,sys
import numpy as np
from runtime import *
from core import metric_row,fixed_threshold_pair,cluster_weights
from vectorized import bootstrap_metrics,bootstrap_pair

def main():
 start=time.monotonic();y=np.array([0,1,0,1,1,0]);p=np.array([.2,.5,.5,.9,.5,.1]);q=1-p;w,_=cluster_weights(['a','a','b','c','d','d'],10000,271828)
 v=bootstrap_metrics(y,p,w);b=bootstrap_pair(y,p,q,.5,w);maxdiff=0
 for i in range(len(w)):
  m=metric_row(y,p,weights=w[i]);z=fixed_threshold_pair(y,p,q,.5,w[i])
  for k in v:
   expected=np.nan if m[k] is None else m[k];assert np.allclose(v[k][i],expected,rtol=0,atol=1e-14,equal_nan=True)
   if np.isfinite(expected):maxdiff=max(maxdiff,abs(float(v[k][i])-expected))
  for k in b:
   expected=np.nan if z[k] is None else z[k];assert np.allclose(b[k][i],expected,rtol=0,atol=1e-14,equal_nan=True)
 write('evidence/E_CPU_acceptance.json',{'status':'PASS','synthetic_resamples':10000,'vectorized_vs_P_scalar_max_abs':maxdiff,'old_model_loads':0,'real_predictions_read':0,'definition_changes':False,'seconds':time.monotonic()-start,'utc':utc()})
 print('CPU_ACCEPTANCE_PASS',flush=True)
if __name__=='__main__':main()
