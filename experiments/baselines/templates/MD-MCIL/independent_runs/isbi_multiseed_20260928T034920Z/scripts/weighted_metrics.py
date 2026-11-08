"""Weighted AP/AUROC used by the MAS strength patient-bootstrap analysis.

Function preserved verbatim from mas_round2/evaluate.py in the archived
mas-round3-snapshot-20260923 source (archive/pre-submission-cleanup-20261108).
"""
import numpy as np

def weighted_metrics(scores,targets,weights):
    """Ties grouped, both signs required, exactly the formal per-class definitions."""
    order=np.argsort(-scores,kind='stable');s=scores[order];y=targets[order];w=weights[:,order]
    ends=np.r_[np.flatnonzero(s[1:]!=s[:-1]),len(s)-1]
    if not len(s):return np.full((len(weights),2),np.nan)
    tp=np.cumsum(w*y[None,:],axis=1)[:,ends];fp=np.cumsum(w*(1-y)[None,:],axis=1)[:,ends]
    dp=np.diff(tp,axis=1,prepend=0);dn=np.diff(fp,axis=1,prepend=0);P=tp[:,-1];N=fp[:,-1]
    prec=np.divide(tp,tp+fp,out=np.zeros_like(tp),where=tp+fp>0)
    ap=np.divide((dp*prec).sum(1),P,out=np.full(len(P),np.nan),where=P>0)
    auc=np.divide(((dn*(tp+np.pad(tp[:,:-1],((0,0),(1,0)))))*.5).sum(1),P*N,out=np.full(len(P),np.nan),where=P*N>0)
    ap[(P==0)|(N==0)]=np.nan;return np.stack([ap,auc],axis=1)
