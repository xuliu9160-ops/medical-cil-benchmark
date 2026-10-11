"""Preparation-only process policy; no model imports."""
import os,sys,json,hashlib,datetime
from pathlib import Path
R=Path(__file__).resolve().parents[1]
B=Path('@WORKSPACE@/midl_validation/20261005T012001Z')
I=Path('@WORKSPACE@/chexpert_asset_inventory/20261006T230945Z')
B2=Path('@WORKSPACE@/midl_validation_round2/20261006T142459Z')
P=Path('@WORKSPACE@/MD-MCIL')
BASE=P/'data/CheXpert/test_assets/official_test_download/chexlocalize/CheXpert'
def utc():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for blob in iter(lambda:f.read(1<<20),b''):h.update(blob)
    return h.hexdigest()
def read(p):return json.loads(Path(p).read_text())
def write(p,data):
    p=R/p if not Path(p).is_absolute() else Path(p)
    if not p.resolve().is_relative_to(R):raise PermissionError('write outside R')
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial')
    tmp.write_text(json.dumps(data,indent=2,ensure_ascii=False,allow_nan=False)+'\n');os.replace(tmp,p)
def stat(p):
    try:
        s=Path(p).stat();return {'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'ctime_ns':s.st_ctime_ns,'inode':s.st_ino,'device':s.st_dev}
    except FileNotFoundError:return None
def guard():
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':raise RuntimeError('CUDA must be hidden')
    for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:
        if os.environ.get(k)!='1':raise RuntimeError(k+' must be 1')
    def hook(event,args):
        paths=[]
        if event=='open':
            path,mode,flags=args
            if isinstance(path,(str,bytes,os.PathLike)) and (flags or 0)&(os.O_WRONLY|os.O_RDWR|os.O_CREAT|os.O_TRUNC|os.O_APPEND): paths=[path]
        elif event in ['os.mkdir','os.remove','os.rmdir','os.chmod']:paths=[args[0]]
        elif event in ['os.rename','os.replace']:paths=list(args[:2])
        elif event in ['subprocess.Popen','os.system','os.fork']:raise PermissionError('subprocess forbidden in preparation')
        for p in paths:
            if not Path(os.fsdecode(p)).resolve().is_relative_to(R):raise PermissionError('write outside R forbidden')
    sys.addaudithook(hook)
