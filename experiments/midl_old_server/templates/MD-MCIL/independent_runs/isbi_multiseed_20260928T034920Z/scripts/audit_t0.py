import pathlib,json,sys,hashlib,csv,subprocess,gc
R=pathlib.Path('@WORKSPACE@/MD-MCIL');B=pathlib.Path('/tmp/isbi_active_path').read_text().strip();B=pathlib.Path(B)
sys.path.insert(0,str(R/'code/four-stage/src'))
import torch
from remcil.training.checkpoint import model_state_sha256
torch.set_num_threads(1)
def read(p):return json.loads(pathlib.Path(p).read_text())
def sha(p):
 h=hashlib.sha256()
 with pathlib.Path(p).open('rb') as f:
  for b in iter(lambda:f.read(8<<20),b''):h.update(b)
 return h.hexdigest()
rows=[];codes={}
for ref in read(B/'references.json')+[dict(reference_path=str(R/f'independent_runs/mas_round3_20260923T201438Z/runs/T0_s{s}'),reference_run_id=f'T0_s{s}',family='four',method='round3',system='U',source='all',code=str(R/'code/mas-round3-snapshot-20260923')) for s in [2028,2029]]:
 root=pathlib.Path(ref['reference_path']);p=root/'checkpoints/complete_T0.pt'
 if not p.exists():continue
 d=torch.load(p,map_location='cpu',weights_only=False,mmap=True);state=d.get('model_state_dict',d.get('model'))
 actual=model_state_sha256(state);assert d.get('model_state_sha256',actual)==actual
 m=d.get('method_state',d.get('method'));mr=d.get('method_state_ref')
 if mr:m=torch.load(p.parent/mr['path'],map_location='cpu',weights_only=False,mmap=True)
 row={k:ref[k] for k in ['reference_run_id','family','method','system','source']}
 row.update(checkpoint=str(p),checkpoint_sha256=sha(p),bytes=p.stat().st_size,model_tensor_sha256=actual,global_step=d.get('global_step',d.get('cursor')),method_state_keys=list(m) if m else [],method_state_ref=mr,si_stats=m.get('stats') if ref['method']=='si' and m else None,protocol_sha256=d.get('protocol_sha256'))
 rows.append(row);print(ref['reference_run_id'],actual,flush=True)
 del d,state,m;gc.collect()
(B/'evidence/t0_direct_audit.json').write_text(json.dumps(rows,indent=2))
for code in sorted({r['code'] for r in read(B/'references.json') if r['code']}):
 codes[code]={'HEAD':subprocess.check_output(['git','-C',code,'rev-parse','HEAD'],text=True).strip(),'status':subprocess.check_output(['git','-C',code,'status','--porcelain'],text=True)}
(B/'evidence/code_status.json').write_text(json.dumps(codes,indent=2))
