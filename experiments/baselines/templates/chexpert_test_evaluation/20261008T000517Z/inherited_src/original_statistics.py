"""Only B weighted rank function; AST-extracted, no old module import."""
import numpy as np
def weighted(u,weights,population):
 y=u['y'];z=u['z'];ids=np.searchsorted(population,u['patients']);order=np.argsort(-z,kind='stable');zz=z[order];yy=y[order];ii=ids[order];starts=np.r_[0,np.flatnonzero(zz[1:]!=zz[:-1])+1];values=[]
 for ww in np.array_split(weights,20):
  w=ww[:,ii];pos=np.add.reduceat(w*yy,starts,axis=1);neg=np.add.reduceat(w*(1-yy),starts,axis=1);tp=np.cumsum(pos,axis=1);nn=np.cumsum(neg,axis=1);Pp=tp[:,-1];Nn=nn[:,-1]
  with np.errstate(divide='ignore',invalid='ignore'):
   ap=np.sum(np.divide(tp,tp+nn,out=np.zeros_like(tp),where=tp+nn>0)*pos,axis=1)/Pp
   auc=np.sum(pos*(Nn[:,None]-nn+.5*neg),axis=1)/(Pp*Nn)
  values.append(np.c_[ap,auc])
 return np.concatenate(values)
