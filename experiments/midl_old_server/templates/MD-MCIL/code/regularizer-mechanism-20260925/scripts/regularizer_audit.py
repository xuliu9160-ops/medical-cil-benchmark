"""Read-only CPU provenance and sparse historical state diagnostics; no image access."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,hashlib,subprocess,time
from pathlib import Path
import torch
from remcil.training.checkpoint import model_state_sha256
ROOT=Path('@WORKSPACE@/MD-MCIL')
STUDY=ROOT/'independent_runs/regularizer_mechanism_20260925T035000Z'
RUNS={'ewc':ROOT/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_ewc','mas':ROOT/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_mas','si':ROOT/'independent_runs/new_baselines_20260919/runs/additional_four_si_20260919_r1'}
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);q=p.with_suffix('.partial');q.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n');os.replace(q,p)
def load(p):return torch.load(p,map_location='cpu',weights_only=False,mmap=True)
def group(n):return n.split('.')[0] if not n.startswith('backbone.') else 'backbone'
def summary(values):
 values=list(values);stride=max(1,sum(v.numel() for v in values)//200000)
 n=zero=0;s=ss=0.;small=[]
 for v in values:
  v=v.detach().cpu().flatten();n+=v.numel();zero+=int((v==0).sum());s+=float(v.double().sum());ss+=float(v.double().square().sum());small.append(v[::stride])
 x=torch.cat(small).double();qs=torch.quantile(x,torch.tensor([.5,.9,.99,.999],dtype=torch.double)).tolist()
 return dict(n=n,mean=s/max(n,1),sum=s,zero_fraction=zero/max(n,1),effective_fraction=s*s/(n*ss) if ss else 0,sampled_p50=qs[0],sampled_p90=qs[1],sampled_p99=qs[2],sampled_p999=qs[3],quantiles='approximately parameter-weighted systematic stride, ~200000 total; exact sums/zeros')
def state(d,p):
 s=d['method_state']
 if s is None:s=load(p.parent/d['method_state_ref']['path'])['method_state']
 return s

def main():
 rows=[];dist=[];si=[];force=[];baseconf=None
 for method,root in RUNS.items():
  cfg=read(root/'resolved_config.json');common={k:v for k,v in cfg['run'].items() if k not in ['run_id','release_freeze','device']};common['data']=cfg['data']
  if baseconf is None:baseconf=common
  assert common==baseconf,(method,'common config mismatch')
  prov=read(root/'provenance.json');env=read(root/'environment.json')
  for idx in range(4):
   stage=f'T{idx}';p=root/'checkpoints'/f'complete_{stage}.pt';d=load(p);s=state(d,p)
   actual=model_state_sha256(d['model_state_dict'])
   assert actual==d['model_state_sha256'] and d['consolidation_complete'] and d['global_step']==(9050 if idx==0 else 6040)
   if method=='si':imp=s['omega'];assert s['active_stage'] is None
   else:
    es=s['consolidation']['entries'];imp={n:torch.zeros_like(v) for n,v in es[-1]['importance'].items()}
    for e in es:
     for n,v in e['importance'].items():imp[n][tuple(slice(0,x) for x in v.shape)]+=v
   for g in ['all']+sorted({group(n) for n in imp}):
    dist.append(dict(method=method,stage=stage,module=g,**summary([v for n,v in imp.items() if g=='all' or group(n)==g])))
   rows.append(dict(run_id=root.name,root=str(root),method=method,stage=stage,model_sha256=actual,protocol_sha256=d['protocol_sha256'],data_manifest_sha256=d['data_manifest_sha256'],method_state_sha256=d['method_state_sha256'],method_state_ref=d['method_state_ref'],hyperparameters=cfg['method'],steps=d['global_step'],code=prov['git'],hardware=env.get('CUDA_VISIBLE_DEVICES'),common_normalized_sha256=hashlib.sha256(json.dumps(common,sort_keys=True).encode()).hexdigest()))
   if method=='ewc' and idx<3:
    sums={}
    for n,pv in d['model_state_dict'].items():
     grad=torch.zeros_like(pv)
     for e in s['consolidation']['entries']:
      a=e['anchor'][n];sl=tuple(slice(0,x) for x in a.shape);grad[sl]+=e['importance'][n]*(pv[sl]-a)
     sums[group(n)]=sums.get(group(n),0)+float(grad.double().square().sum())
    force.append(dict(boundary=stage,next_stage=f'T{idx+1}',lambda_ewc=1,reg_gradient_norm=sum(sums.values())**.5,module_norm={k:v**.5 for k,v in sums.items()}))
   if method=='si':
    q=load(root/'checkpoints'/f'resume_{stage}.pt');ps=q['method_state'];assert not q['consolidation_complete'] and ps['active_stage']==stage
    assert model_state_sha256(q['model_state_dict'])==actual
    for g in ['all']+sorted({group(n) for n in imp}):
     names=[n for n in imp if g=='all' or group(n)==g];n=sum(imp[k].numel() for k in names);neg=clip=small=0;pathsum=negative=0.;dsum=0.;maxratio=0.;err=0.
     for k in names:
      delta=(q['model_state_dict'][k]-ps['anchor'][k]).square();w=ps['path'][k];candidate=ps['omega'][k]+w/(delta+.1)
      neg+=int((w<0).sum());clip+=int((candidate<0).sum());small+=int((delta<.001).sum());pathsum+=float(w.double().sum());negative+=float(w[w<0].double().sum());dsum+=float(delta.double().sum());maxratio=max(maxratio,float(delta.max())/.1);err=max(err,float((candidate.clamp_min(0)-imp[k]).abs().max()))
     assert err==0
     si.append(dict(stage=stage,module=g,parameter_count=n,negative_path_fraction=neg/n,clipped_after_sum_fraction=clip/n,net_square_over_damping_mean=dsum/n/.1,net_square_over_damping_max=maxratio,fraction_delta_square_below_damping_percent=small/n,path_sum=pathsum,negative_path_sum=negative,reconstructed_omega_max_error=err,path_steps=ps['stats']['path_steps']))
   print(method,stage,'verified',flush=True)
  del d,s,imp
 assert len({r['model_sha256'] for r in rows if r['stage']=='T0'})==1
 write(STUDY/'evidence/comparability.json',dict(status='PASS',measured_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),runs=rows,baseline_reuse=True,t0_rebuilds=0))
 write(STUDY/'analysis/importance_distribution.json',dist);write(STUDY/'analysis/si_path_diagnostics.json',si);write(STUDY/'analysis/ewc_start_force.json',force)
 import csv
 for name,rs in [('importance_distribution',dist),('si_path_diagnostics',si),('comparability',rows)]:
  with (STUDY/'analysis'/f'{name}.csv').open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rs[0]));w.writeheader();w.writerows(rs)
if __name__=='__main__':main()
