from pathlib import Path
import shutil,json,subprocess,csv,hashlib
from runtime import B,R,read,write,sha
refs=read(B/'references.json');items=[]
def take(p):
 p=Path(p)
 if not p.is_file():return
 dest=B/'references'/p.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,dest)
 items.append({'source':str(p),'relative_path':str(dest.relative_to(B)),'bytes':p.stat().st_size,'sha256':sha(dest)})
for code in sorted({r['code'] for r in refs}):
 for f in (Path(code)/'src/remcil').rglob('*.py'):take(f)
for p in [R/'code/unified-vs-separate-20260919/scripts/uvs/separate.py',R/'code/unified-vs-separate-20260919/scripts/uvs/prepare.py',R/'code/regularizer-mechanism-20260925/scripts/regularizer_study/run.py',R/'independent_runs/coordination_20260919/scheduler.py',R/'independent_runs/coordination_20260919/submit.py',R/'independent_runs/coordination_20260919/README.md',R/'experiments/formal/release_v0.2.0_4stage_seed2027_r1/logs/mas_attempt1.json',R/'experiments/formal/release_v0.2.0_4stage_seed2027_r1/release_freeze.json',R/'independent_runs/shared5_three_stage_s2027_20260919_r1/data/label_mapping.json']:
 take(p)
for name in ['benchmark_v0.1.1','benchmark_v0.2.0','benchmark_v0.3.0_exposure','benchmark_v0.3.0_delayed']:
 for f in ['protocol.json','README.md']:take(R/'data'/name/f)
for ref in refs:
 root=Path(ref['reference_path']);cfg=read(root/'resolved_config.json')
 if cfg.get('run',{}).get('release_freeze'):take(cfg['run']['release_freeze'])
 for f in ['environment.json','resolved_config.json','provenance.json','status.json']:take(root/f)
write(B/'evidence/REFERENCE_FILES.json',items)
write(B/'evidence/AGENTS_SEARCH.json',{'searched_ancestors':['/AGENTS.md','/mnt/AGENTS.md','@SHARED_STORAGE@/AGENTS.md','@SHARED_STORAGE@/users/AGENTS.md','@WORKSPACE@/AGENTS.md',str(R/'AGENTS.md')],'found_applicable_files':[],'project_status_note':'root CURRENT_STATUS.md is old launch-time state; raw configurations and completed run artifacts used instead'})
# Confirm S-full aggregates reproduce the original two-model evaluation.
old=list(csv.DictReader((R/'independent_runs/unified_vs_separate_20260919/results/capability_table.csv').open()));new=list(csv.DictReader((B/'derived/STAGE_SUMMARY.csv').open()));checks=[]
for n in new:
 if n['protocol_family']=='four' and n['system']=='S-full' and n['seed']=='2027' and n['method'] in ['mas','joint']:
  candidates=[o for o in old if o['protocol']=='four' and o['system']=='S-full' and o['method']==n['method'] and o['stage']==n['stage']]
  assert len(candidates)==1
  o=candidates[0];err=abs(float(o['mAP'])-float(n['mAP']));assert err<1e-12
  checks.append({'method':n['method'],'stage':n['stage'],'mAP_absolute_error':err,'status':'PASS'})
write(B/'evidence/S_FULL_RECONSTRUCTION.json',checks)
print('reference files',len(items),'S-full aggregation checks',len(checks))
