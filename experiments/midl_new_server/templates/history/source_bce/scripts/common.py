import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='4'
os.environ['CUDA_VISIBLE_DEVICES']=''
import pathlib,sys,json,hashlib,time,datetime,resource,csv
OUTPUT_ROOT=pathlib.Path(__file__).resolve().parents[1]
SOURCE_ROOT=pathlib.Path('${WORK}/history/readout')
assert OUTPUT_ROOT!=SOURCE_ROOT
sys.path.insert(0,str(OUTPUT_ROOT/'code'))
import numpy as np
import torch
from average_precision import compute_per_class_ap
from auroc import compute_per_class_auroc
from readout import compact,FixedReadout
from bce_solver import bce_fit
torch.set_num_threads(4);torch.manual_seed(2027);np.random.seed(2027);torch.use_deterministic_algorithms(True)
SOURCES=['native_2d','native_3d'];STAGES=['T0','T1','T2','T3'];INTRO={'T0':list(range(6)),'T1':list(range(6,10)),'T2':list(range(10,14)),'T3':list(range(14,18))};SHARED=[0,1,6,10,14]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def arrhash(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,d):
 p=pathlib.Path(p);assert p.resolve().is_relative_to(OUTPUT_ROOT)
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(d,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def save_np(p,**arrays):
 p=pathlib.Path(p);assert p.resolve().is_relative_to(OUTPUT_ROOT);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
 with open(t,'wb') as f:np.savez(f,**arrays)
 t.replace(p)
def dumpcsv(p,rows):
 if not rows:return
 assert p.resolve().is_relative_to(OUTPUT_ROOT);p.parent.mkdir(parents=True,exist_ok=True)
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def mean(v):
 v=[x for x in v if x is not None];return float(np.mean(v)) if v else None
def labels(stage,source,split):
 assert stage in STAGES and source in SOURCES and split in ['train','dev']
 return np.load(SOURCE_ROOT/f'outputs/labels/{stage}_{source}_{split}.npz',allow_pickle=False)
def features():
 x=np.load(SOURCE_ROOT/'outputs/features/dino/features.npy',mmap_mode='r',allow_pickle=False);assert x.shape==(88083,768) and x.dtype==np.float32 and not x.flags.writeable;return x
CLASS_NAMES=read(SOURCE_ROOT/'freeze.json')['classes']
def metrics(scores,stage):
 n=sum(len(INTRO[s]) for s in STAGES[:STAGES.index(stage)+1]);rows=[]
 for source in SOURCES:
  lab=labels(stage,source,'dev');y=torch.from_numpy(lab['y'][:,:n]);m=torch.from_numpy(lab['mask'][:,:n]);s=torch.from_numpy(scores[source])
  aps=compute_per_class_ap(s,y,m);aucs=compute_per_class_auroc(s,y,m)
  for a,u in zip(aps,aucs):rows.append(dict(source=source,class_id=a.class_index,class_name=CLASS_NAMES[a.class_index],AP=a.average_precision if a.defined else None,AUROC=u.auroc if u.defined else None,positive=a.num_positive,negative=a.num_negative,AP_undefined_reason=a.undefined_reason,AUROC_undefined_reason=u.undefined_reason))
 per={k:[mean([r[k] for r in rows if r['class_id']==c]) for c in range(n)] for k in ['AP','AUROC']}
 return dict(stage=stage,details=rows,per_disease=per,macro={k:mean(v) for k,v in per.items()},per_source={s:{k:mean([r[k] for r in rows if r['source']==s]) for k in ['AP','AUROC']} for s in SOURCES})
def evaluate(theta,X,stage):
 scores={}
 for si,s in enumerate(SOURCES):
  lab=labels(stage,s,'dev');z=np.column_stack([X[lab['idx']].astype(np.float64),np.ones(len(lab['idx']))]);t=theta[si] if theta.ndim==3 else theta;scores[s]=z@t.T
 return metrics(scores,stage),scores
def verify_metrics(a,b,tolerance=1e-8):
 assert a['stage']==b['stage'];maximum=0.
 assert len(a['details'])==len(b['details'])
 for x,y in zip(a['details'],b['details']):
  for k in ['source','class_id','class_name','positive','negative','AP_undefined_reason','AUROC_undefined_reason']:assert x[k]==y[k],(k,x[k],y[k])
  for k in ['AP','AUROC']:
   if x[k] is None:assert y[k] is None
   else:maximum=max(maximum,abs(x[k]-y[k]));assert abs(x[k]-y[k])<=tolerance
 for k in ['AP','AUROC']:maximum=max(maximum,abs(a['macro'][k]-b['macro'][k]));assert abs(a['macro'][k]-b['macro'][k])<=tolerance
 return maximum

def row_data(h,y,mask,a,q):
 assert q>0 and mask.any();z=torch.from_numpy(np.column_stack([np.asarray(h[mask],dtype=np.float64),np.ones(int(mask.sum()))]));yy=torch.from_numpy(np.asarray(y[mask],dtype=np.float64));w=torch.full((len(yy),),a/q,dtype=torch.float64)
 assert torch.allclose(w,torch.full_like(w,1/len(w)),atol=1e-15,rtol=1e-15);assert abs(float(w.sum())-1)<1e-12
 return z,yy,w
