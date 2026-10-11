"""Reusable compact source-routed fixed linear readout; no task ID required."""
import numpy as np
import torch
class FixedReadout(torch.nn.Module):
 def __init__(self,rows,row_map):
  super().__init__();rows=torch.as_tensor(rows,dtype=torch.float64);self.weight=torch.nn.Parameter(rows[:,:-1].clone(),requires_grad=False);self.bias=torch.nn.Parameter(rows[:,-1].clone(),requires_grad=False);self.register_buffer('row_map',torch.as_tensor(row_map,dtype=torch.int64))
 def forward(self,features,source):
  si={'native_2d':0,'native_3d':1}[source];indices=self.row_map[si];return torch.nn.functional.linear(features.to(torch.float64),self.weight[indices],self.bias[indices])
 @classmethod
 def load(cls,path):
  data=np.load(path);return cls(data['rows'],data['row_map'])
def compact(theta,shared):
 if theta.ndim==2:return theta,np.tile(np.arange(len(theta)),(2,1))
 n=theta.shape[1];rows=[];mapping=np.zeros((2,n),dtype=np.int64)
 for c in range(n):
  if c in shared:
   for s in range(2):mapping[s,c]=len(rows);rows.append(theta[s,c])
  else:
   assert np.array_equal(theta[0,c],theta[1,c]);mapping[:,c]=len(rows);rows.append(theta[0,c])
 return np.stack(rows),mapping
