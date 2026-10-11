import os,sys,json,hashlib,pathlib,datetime,time,resource
R=pathlib.Path(__file__).resolve().parents[1]
P=pathlib.Path('${WORK}/history/pretraining')
sys.path.insert(0,str(R/'code/src'))
import numpy as np
import torch
from remcil.training.runner import RunPlan
from remcil.training.checkpoint import load_checkpoint,model_state_sha256
from remcil.data.labels import encode_sample_labels,encode_evaluation_labels
from remcil.training.runtime_paths import row_fingerprint
SOURCES=['native_2d','native_3d'];STAGES=['T0','T1','T2','T3'];ARMS=['scratch','dino'];SHARED=[0,1,6,10,14]
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def digest(x):return hashlib.sha256(json.dumps(x,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def arrhash(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def write(p,x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False));t.replace(p)
def read(p):return json.loads(pathlib.Path(p).read_text())
def npwrite(p,**x):
 p=pathlib.Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.partial')
 with open(t,'wb') as f:np.savez(f,**x)
 t.replace(p)
def runtime():
 torch.set_num_threads(4);torch.manual_seed(2027);np.random.seed(2027)
 torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
 torch.backends.mha.set_fastpath_enabled(False);torch.use_deterministic_algorithms(True)
def plan(arm='scratch'):return RunPlan.from_json(R/f'configs/{arm}.json')
def provider():
 p=plan();v=p.build_provider();orig=v._rows
 allowed={f'{pre}_{s.lower()}_{sp}' for pre in ['mimic','ctrate'] for s in STAGES for sp in ['train','dev']}
 def guarded(name):
  if name not in allowed:raise RuntimeError('READOUT train/dev whitelist rejected '+name)
  return orig(name)
 v._rows=guarded
 def no(*a,**kw):raise RuntimeError('test access forbidden')
 v.eval_loaders=no;return p,v

def load_model(arm):
 f=read(R/'freeze.json');p=plan(arm);path=P/f'outputs/t0/{arm}/complete.pt'
 assert sha(path)==f['checkpoints'][arm]['complete_sha256']
 loaded=load_checkpoint(path,p.spec);assert loaded.epoch==10 and loaded.global_step==9050
 m=loaded.model;assert model_state_sha256(m.state_dict())==f['checkpoints'][arm]['model_sha256']
 assert all(x.eps==1e-6 for x in m.modules() if isinstance(x,torch.nn.LayerNorm))
 m.eval();m.requires_grad_(False);return m

def label_path(stage,source,split):
 assert stage in STAGES and source in SOURCES and split in ['train','dev']
 return R/f'outputs/labels/{stage}_{source}_{split}.npz'
def train_labels(stage,source):return np.load(label_path(stage,source,'train'))
def dev_labels(stage,source):return np.load(label_path(stage,source,'dev'))
def feature_matrix(arm):
 p=R/f'outputs/features/{arm}/features.npy';assert read(p.parent/'complete.json')['sha256']==sha(p)
 return np.load(p,mmap_mode='r')
def report_metrics(scores,stage):
 from remcil.evaluation.average_precision import compute_per_class_ap
 from remcil.evaluation.auroc import compute_per_class_auroc
 spec=plan().spec;n=len(spec.seen_class_indices(stage));rows=[]
 for source in SOURCES:
  lab=dev_labels(stage,source);y=torch.from_numpy(lab['y'][:,:n]);mask=torch.from_numpy(lab['mask'][:,:n]);s=torch.as_tensor(scores[source])
  ap=compute_per_class_ap(s,y,mask);auc=compute_per_class_auroc(s,y,mask)
  for a,u in zip(ap,auc):
   rows.append(dict(source=source,class_id=a.class_index,class_name=spec.global_classes[a.class_index],AP=a.average_precision if a.defined else None,AUROC=u.auroc if u.defined else None,positive=a.num_positive,negative=a.num_negative,AP_undefined_reason=a.undefined_reason,AUROC_undefined_reason=u.undefined_reason))
 def mean(v):return float(np.mean(v)) if v else None
 perclass={k:[mean([r[k] for r in rows if r['class_id']==c and r[k] is not None]) for c in range(n)] for k in ['AP','AUROC']}
 return dict(stage=stage,details=rows,per_disease=perclass,macro={k:mean([v for v in x if v is not None]) for k,x in perclass.items()},per_source={s:{k:mean([r[k] for r in rows if r['source']==s and r[k] is not None]) for k in ['AP','AUROC']} for s in SOURCES})
