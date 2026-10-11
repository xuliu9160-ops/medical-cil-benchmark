
# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import pathlib,json,csv,copy,shutil,subprocess,shlex
R=pathlib.Path('@WORKSPACE@/MD-MCIL');B=pathlib.Path('/tmp/isbi_active_path').read_text().strip();B=pathlib.Path(B)
def read(p):return json.loads(pathlib.Path(p).read_text())
def write(p,d):pathlib.Path(p).write_text(json.dumps(d,indent=2)+'\n')
def csvwrite(p,rows):
 with pathlib.Path(p).open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)
refs=[]
def add(fam,m,rel,system='U',source='all',group='A'):
 p=R/rel;assert p.is_dir(),p
 cfg=read(p/'resolved_config.json');env=read(p/'environment.json');prov=read(p/'provenance.json') if (p/'provenance.json').exists() else {}
 code=prov.get('git',{}).get('repository') or ('@WORKSPACE@/MD-MCIL/code/unified-vs-separate-20260919' if system=='S-full' else env.get('cwd'))
 refs.append(dict(family=fam,method=m,system=system,source=source,group=group,reference_run_id=p.name,reference_path=str(p),code=code,code_commit=prov.get('git',{}).get('commit'),historical_visible=env.get('CUDA_VISIBLE_DEVICES'),historical_gpu_name=env.get('gpu'),status=read(p/'status.json').get('status')))
for m in ['vanilla','ewc','si','mas','lwf','er','derpp','agem','mir','rclp','rebll','rldam','joint']:
 rel=f'experiments/formal/formal_v020_4stage_s2027_20260912_r1_{m}'
 if m in ['ewc','si']:rel=f'independent_runs/regularizer_mechanism_20260925T035000Z/runs/{m}_strength_2'
 if m in ['agem','mir','rclp','rebll','rldam']:rel=f'independent_runs/new_baselines_20260919/runs/additional_four_{m}_20260919_r1'
 if m=='joint':rel='experiments/formal/formal_joint_four_stage_s2027_20260913_r1'
 add('four',m,rel)
for m in ['vanilla','mas','joint']:
 for source in ['native_2d','native_3d']:add('four',m,f'independent_runs/unified_vs_separate_20260919/runs/uvs_four_{m}_{source}_20260919_r1','S-full',source,'B')
for fam in ['three','exposure','delayed']:
 for m in ['vanilla','er','derpp','lwf','mas']:
  rel=f'experiments/formal/formal_v011_s2027_20260909_r3_{m}' if fam=='three' else f'experiments/formal/cr_candidates_s2027_20260913_r1/independent_runs/cr_{fam}_{m}_s2027_20260913_r1'
  add(fam,m,rel,group='C')
for m in ['vanilla','mas']:add('shared5',m,f'independent_runs/shared5_three_stage_s2027_20260919_r1/runs/shared5_{m}_s2027_r1',group='D')
assert len(refs)==36
csvwrite(B/'REFERENCE_MAP.csv',refs);write(B/'references.json',refs)
models=[];repl=[]
for ref in refs:
 seeds=[2028,2029]
 if ref['family']=='four' and ((ref['system']=='U' and ref['method'] in ['vanilla','er','derpp','agem','rclp']) or (ref['system']=='S-full' and ref['method']=='vanilla')):seeds=[2027]+seeds
 for seed in seeds:
  row=dict(ref);row['seed']=seed;row['group']='E' if seed==2027 else ref['group'];row['priority']=1 if row['group'] in ['A','B','E'] else 2 if ref['family']=='shared5' or (ref['family']=='three' and ref['method'] in ['vanilla','mas']) else 3
  row['run_id']=f"isbi_{ref['family']}_{ref['system'].replace('-','')}_{ref['method']}_{ref['source']}_s{seed}"
  row['system_id']=f"isbi_{ref['family']}_{ref['system'].replace('-','')}_{ref['method']}_s{seed}"
  row['gpu']=seed-2028 if seed!=2027 else 1
  row['run_root']=str(B/'runs'/row['run_id']);row['status']='PENDING_PREPARATION'
  models.append(row)
  if seed==2027:repl.append(dict(old_run_id=ref['reference_run_id'],replacement_run_id=row['run_id'],system_id=row['system_id'],fixed_adoption_reason='user-prespecified MAS-group T0; unconditional replacement irrespective of outcomes',status='PENDING'))
assert len(models)==79 and len({r['system_id'] for r in models})==72
write(B/'models.json',models);csvwrite(B/'TARGET_MODELS.csv',models);csvwrite(B/'REPLACEMENT_MAP.csv',repl)
systems=[]
for sid in dict.fromkeys(r['system_id'] for r in models):
 rs=[r for r in models if r['system_id']==sid];systems.append({**{k:rs[0][k] for k in ['system_id','group','priority','family','method','system','seed','status']},'model_run_ids':';'.join(r['run_id'] for r in rs),'reference_run_ids':';'.join(r['reference_run_id'] for r in rs)})
csvwrite(B/'TARGET_SYSTEMS.csv',systems)
write(B/'GPU_ASSIGNMENT.json',{'new_seeds':{'2028':{'physical_index':0,'uuid':'@GPU0_UUID@','name':'NVIDIA RTX 4000 Ada Generation'},'2029':{'physical_index':1,'uuid':'@GPU1_UUID@','name':'NVIDIA RTX PRO 4500 Blackwell'}},'E_U':{'physical_index':1,'uuid':'@GPU1_UUID@','evidence':str(R/'experiments/formal/release_v0.2.0_4stage_seed2027_r1/logs/mas_attempt1.json')},'E_S_full':{'status':'VERIFYING_PER_SOURCE'},'rule':'single fixed physical GPU per seed; new common T0 required if SI trajectory missing; actual UUID checked at launch'})
shutil.copy2(R/'independent_runs/coordination_20260919/state.json',B/'evidence/queue_before.json')
shutil.copy2('/tmp/isbi_prepare.py',B/'scripts/prepare_inventory.py')
print(B);print('references',len(refs),'models',len(models),'systems',len(systems))
