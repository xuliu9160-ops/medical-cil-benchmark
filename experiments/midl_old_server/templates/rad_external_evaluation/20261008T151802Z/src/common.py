import os, sys, json, hashlib, datetime, pathlib, csv
R=pathlib.Path(__file__).resolve().parents[1]
BASE=pathlib.Path('@WORKSPACE@')
PROJECT=BASE/'MD-MCIL'; RAW=PROJECT/'data/RAD-ChestCT/raw'
E=BASE/'chexpert_test_evaluation/20261008T000517Z'; X=BASE/'chexpert_pool20_completion/20261008T011410Z'
B=BASE/'midl_validation/20261005T012001Z'; V=BASE/'midl_validation_round2/20261006T142459Z'
def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def read(p): return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(4<<20),b''): h.update(b)
 return h.hexdigest()
def write(p,o):
 p=pathlib.Path(p);p=p if p.is_absolute() else R/p
 assert p.resolve().is_relative_to(R)
 p.parent.mkdir(parents=True,exist_ok=True);t=p.with_name(p.name+'.tmp');t.write_text(json.dumps(o,ensure_ascii=False,indent=2,allow_nan=False,default=str)+'\n');os.replace(t,p)
def csvwrite(p,rows):
 p=R/p;rows=list(rows)
 if not rows:return
 with p.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def stat(p):
 s=pathlib.Path(p).stat();return dict(size=s.st_size,mtime_ns=s.st_mtime_ns,inode=s.st_ino,device=s.st_dev)
def cpu():
 os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',MPLCONFIGDIR=str(R/'private/mpl'))
 import ctypes,ctypes.util
 old=ctypes.util.find_library;ctypes.util.find_library=lambda n:'libdl.so.2' if n=='dl' else old(n)
 import torch
 ctypes.util.find_library=old
 torch.set_num_threads(1);torch.set_num_interop_threads(1)
 sys.path.insert(0,str(R/'private/frozen_model_code'))
 return torch
