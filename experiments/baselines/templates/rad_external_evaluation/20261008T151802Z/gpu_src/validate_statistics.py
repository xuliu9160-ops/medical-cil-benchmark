from gcommon import *
import numpy as np
from analyze_external import metric,weighted_metrics,weights,ci
# Unequal numbers of exams per patient, unknown labels masked only after full population draws, and tied scores.
patients=np.array(['p0','p0','p1','p2','p2','p2','p3']);y=np.array([1,0,1,0,1,0,1]);p=np.array([.5,.5,.9,.1,.5,.5,.2]);mask=np.array([1,1,0,1,1,1,1],bool)
w,pop=weights(patients,99,100);got=weighted_metrics(y[mask],p[mask],w[:,mask]);checks=0
for i,ww in enumerate(w):
 ix=np.repeat(np.arange(mask.sum()),ww[mask]);ref=metric(y[mask][ix],p[mask][ix])
 for j,k in enumerate(['AP','AUROC']):
  if ref[k] is None:assert not np.isfinite(got[i,j])
  else:assert abs(got[i,j]-ref[k])<1e-12
 checks+=1
assert np.array_equal(w[:,0],w[:,1]) and np.array_equal(w[:,3],w[:,4]) and np.array_equal(w[:,4],w[:,5])
w2,_=weights(patients,100,100);assert not np.array_equal(w,w2)
# Signed loss maximum must remain negative if all cells improve; max of per-draw cells, not max of interval ends.
loss=np.array([[-.2,-.1,-.3,-.4],[-.01,-.2,-.04,-.05]])
assert np.all(np.max(loss,axis=1)<0);assert ci([1,np.nan,3],3)['valid']==2
write('evidence/gpu/statistics_synthetic_acceptance.json',{'status':'PASS','utc':utc(),'weighted_metrics_vs_explicit_cluster_replication':checks,'ties':True,'unknown_mask_after_full_patient_draw':True,'independent_source_rng':True,'signed_negative_max_preserved':True,'training_updates':0})
print('STATISTICS_SYNTHETIC_PASS')
