"""Vectorized implementations of the unchanged P bootstrap definitions."""
import numpy as np
from original_statistics import weighted
from core import metric_row,percentile_ci,difference_in_differences

def bootstrap_metrics(y,p,w):
 y=np.asarray(y);p=np.asarray(p);w=np.asarray(w,dtype=float);n=w.sum(1);pos=w@y;neg=n-pos
 if len(y)==0:return {k:np.full(len(w),np.nan) for k in ['AP','AUROC','ECE','Brier']}
 out=weighted({'y':y,'z':p,'patients':np.arange(len(y))},w,np.arange(len(y)))
 out[(pos==0)|(neg==0)]=np.nan
 with np.errstate(divide='ignore',invalid='ignore'):
  brier=(w@((p-y)**2))/n;ece=np.zeros(len(w));bins=np.minimum((p*10).astype(int),9)
  for k in range(10):
   m=bins==k
   if m.any():ece+=np.abs(w[:,m]@(p-y)[m])/n
 ece[n==0]=np.nan
 return {'AP':out[:,0],'AUROC':out[:,1],'ECE':ece,'Brier':brier}

def bootstrap_pair(y,old,new,t,w):
 y=np.asarray(y);a=np.asarray(old)>=t;b=np.asarray(new)>=t;pos=y==1;neg=y==0;w=np.asarray(w,dtype=float)
 np_=w@pos;nn=w@neg;ot=w@(pos&a);nt=w@(pos&b);otn=w@(neg&~a);ntn=w@(neg&~b);lost=w@(pos&a&~b)
 with np.errstate(divide='ignore',invalid='ignore'):
  return {'sensitivity_change':(nt-ot)/np_,'specificity_change':(ntn-otn)/nn,'lost_over_all_positive':lost/np_,'lost_over_old_true_positive':lost/ot,'old_sensitivity':ot/np_,'old_specificity':otn/nn,'new_sensitivity':nt/np_,'new_specificity':ntn/nn}

def paired_auc_did(y,a0,a3,b0,b3,weights):
 arrays=[a0,a3,b0,b3];point=[metric_row(y,p)['AUROC'] for p in arrays];draw=[bootstrap_metrics(y,p,weights)['AUROC'] for p in arrays]
 result=difference_in_differences(*draw)
 return {'estimate':None if None in point else float(difference_in_differences(*point)),**percentile_ci(result,len(weights))},result
