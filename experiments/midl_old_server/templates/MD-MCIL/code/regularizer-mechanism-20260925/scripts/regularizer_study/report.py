"""Frozen-candidate CPU report. Never infer missing costs or historical paths."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import json,zipfile,hashlib,subprocess,time
import numpy as np
from common import *
from evaluate import measure,csvwrite,mean

def package(final=False):
 paths=[]
 for directory in ['analysis','evidence','configs','queue']:
  paths += [p for p in (STUDY/directory).rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.md','.png','.xml','.patch'] and p.stat().st_size<10_000_000]
 paths += [p for p in STUDY.glob('*') if p.suffix in ['.json','.md','.jsonl']]
 paths += [p for p in (STUDY/'logs').glob('cpu*.log') if p.stat().st_size<1_000_000]
 path=STUDY/('regularizer_mechanism_evidence.zip' if final else 'regularizer_mechanism_preparation.zip')
 inventory=[]
 with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as z:
  for p in sorted(set(paths)):
   rel=str(p.relative_to(STUDY));z.write(p,rel);inventory.append(dict(archive_path=rel,server_path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
  for p in sorted((CODE/'scripts/regularizer_study').glob('*.py'))+[CODE/'scripts/regularizer_audit.py',CODE/'src/remcil/methods/regularizer_study.py',CODE/'tests/regularizer_study/test_mechanisms.py']:
   rel='reproduction/'+str(p.relative_to(CODE));z.write(p,rel);inventory.append(dict(archive_path=rel,server_path=str(p),bytes=p.stat().st_size,sha256=sha(p)))
  z.writestr('inventory.json',json.dumps(inventory,indent=2));assert z.testzip() is None
 with zipfile.ZipFile(path) as z:assert z.testzip() is None
 info=dict(path=str(path),bytes=path.stat().st_size,sha256=sha(path),zip_crc='PASS',members=len(inventory)+1)
 write(path.with_suffix('.validation.json'),info);path.with_suffix('.zip.sha256').write_text(info['sha256']+'  '+path.name+'\n');return info

def cost(root):
 root=Path(root);status=read(root/'status.json');events=[]
 p=root/'diagnostics/events.jsonl'
 if p.exists():events=[json.loads(s) for s in p.read_text().splitlines() if s]
 import torch
 ck=torch.load(root/'checkpoints/complete_T3.pt',map_location='cpu',weights_only=False,mmap=True)
 st=ck['method_state']
 if st is None:st=torch.load(root/'checkpoints'/ck['method_state_ref']['path'],map_location='cpu',weights_only=False,mmap=True)['method_state']
 def tensorbytes(x):
  if torch.is_tensor(x):return x.numel()*x.element_size()
  if isinstance(x,dict):return sum(tensorbytes(v) for v in x.values())
  if isinstance(x,(list,tuple)):return sum(tensorbytes(v) for v in x)
  return 0
 registry=root.parent/'registry.jsonl';epoch_wall=None
 if registry.exists():
  relevant=[json.loads(x) for x in registry.read_text().splitlines() if x and root.name in x]
  spans=[x['wall_seconds'] for x in relevant if x.get('run_id')==root.name and x.get('event_type')=='epoch_complete' and x.get('stage')!='T0' and 'wall_seconds' in x]
  epoch_wall=sum(spans) if spans else None
 return dict(incremental_epoch_wall_seconds_including_checkpoint=epoch_wall,run_id=root.name,server_root=str(root),wall_seconds_last_process=status.get('wall_seconds'),peak_vram_bytes=status.get('peak_vram_bytes'),importance_seconds=sum(r['importance_seconds'] for r in events if r['event']=='consolidation') if events else None,algorithm_state_tensor_bytes=tensorbytes(st),all_checkpoint_disk_bytes=sum(p.stat().st_size for p in (root/'checkpoints').glob('*') if p.is_file()),new_T0_updates=0 if (root/'t0_adoption.json').exists() else None,hardware=read(root/'environment.json').get('CUDA_VISIBLE_DEVICES'),cost_note='historic missing split timings are blank; wall time includes train, evaluation, importance and I/O; no cross-GPU speed claim')

def main():
 freeze=read(STUDY/'candidate_freeze.json');decisions=freeze['decisions'];roots={k:str(v) for k,v in RUNS.items()}
 reference=read(STUDY/'evidence/mas_reference.json')
 for item in reference['references']:
  if item['eligible_strength_reference']:roots[item['label']]=item['root']
 for d in decisions.values():
  for r in d.get('runs',[]):roots[r['run_id']]=r['root']
 budget=read(STUDY/'budget.json') if (STUDY/'budget.json').exists() else {'sequences':[]}
 for item in budget['sequences']:
  if (STUDY/'runs'/item['run_id']/'verification.json').exists():roots[item['run_id']]=str(STUDY/'runs'/item['run_id'])
 # Deduplicate only identical paths, retaining original method aliases.
 unique={}
 for k,v in roots.items():unique.setdefault(str(Path(v)),k)
 roots=unique;allst=[];allcells=[];allclasses=[];allret=[];table=[];costs=[];inventory=[]
 for root,label in roots.items():
  if not (Path(root)/'checkpoints/complete_T3.pt').exists():continue
  for split in ['dev','test']:
   r,st,ce,cl,re=measure(root,split)
   for rows in [[r],st,ce,cl,re]:
    for x in rows:x['label']=label
   table.append(r);allst+=st;allcells+=ce;allclasses+=cl;allret+=re
  costs.append(dict(label=label,**cost(root)))
  inventory.append(dict(label=label,run_id=Path(root).name,root=root,checkpoints=str(Path(root)/'checkpoints'),predictions=str(Path(root)/'predictions'),configs=str(Path(root)/'resolved_config.json'),reports=str(Path(root)/'reports'),status=read(Path(root)/'status.json')['status'],provenance=read(Path(root)/'provenance.json'),hyperparameters=read(Path(root)/'resolved_config.json')['method']))
 for name,rows in [('main_table',table),('stage_metrics',allst),('source_metrics',allcells),('class_metrics',allclasses),('source_retention',allret),('costs',costs),('run_inventory',inventory)]:csvwrite(STUDY/'analysis'/f'{name}.csv',rows)
 write(STUDY/'analysis/results.json',dict(table=table,stage_metrics=allst,source_metrics=allcells,class_metrics=allclasses,retention=allret,costs=costs))
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 tests=[r for r in table if r['split']=='test'];fig,ax=plt.subplots(figsize=(10,4));ax.bar([r['label'] for r in tests],[r['final_AP']*100 for r in tests]);ax.set_ylabel('Final disease-balanced mAP (%)');ax.tick_params(axis='x',rotation=30);fig.tight_layout();fig.savefig(STUDY/'analysis/main_comparison.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(2,2,figsize=(13,8))
 for i,source in enumerate(['native_2d','native_3d']):
  for j,metric in enumerate(['AP','AUROC']):
   ax=axs[i,j]
   for r in tests:
    rows=[x for x in allret if x['run_id']==r['run_id'] and x['split']=='test' and x['source']==source and x['metric']==metric and x['shared'] and x['observation']=='retention'];ax.plot([x['disease'] for x in rows],[x['change']*100 if x['change'] is not None else np.nan for x in rows],marker='.',label=r['label'])
   ax.axhline(0,color='grey',lw=.6);ax.set_title(source+' '+metric);ax.set_ylabel('Final minus first learned (pp)');ax.tick_params(axis='x',rotation=20)
 axs[0,0].legend(fontsize=7);fig.tight_layout();fig.savefig(STUDY/'analysis/shared_retention.png',dpi=160);plt.close(fig)
 fig,axs=plt.subplots(1,2,figsize=(10,4));dist=read(STUDY/'analysis/importance_distribution.json')
 for m in ['ewc','si','mas']:
  q=[x for x in dist if x['method']==m and x['module']=='backbone'];axs[0].plot([x['stage'] for x in q],[x['effective_fraction'] for x in q],marker='o',label=m)
 axs[0].set(ylabel='Effective support fraction (backbone)',yscale='log');axs[0].legend()
 for m in ['ewc','si']:
  p=STUDY/'evidence'/f'{m}_probe.json'
  if p.exists():
   q=read(p)['probe_rows']
   for name in [m,'mas']:
    rows=[x for x in q if x['method']==name and x['step']>1];axs[1].plot([x['step'] for x in rows],[x['modules']['all']['rho'] for x in rows],marker='o',label=f'{name} on {m} lane')
 axs[1].set(xlabel='Discarded T1 update',ylabel='Actual coefficient gradR / gradL',yscale='log');axs[1].legend(fontsize=8);fig.tight_layout();fig.savefig(STUDY/'analysis/diagnostic.png',dpi=160);plt.close(fig)
 lines=['# EWC / SI / MAS 机制比较结果','\n本报告在候选冻结后生成。普通四阶段、seed 2027；开发使用完整合法 dev 的离线开发协议，不能称为不访问历史验证信息的在线适应。test 只用于冻结后的统一汇总。', '\n## 实测事实','三个原基线的实际 T0 权重完全一致（8067619e…47c59）；SI complete_T0 含真实9050步路径累计的重要性。四阶段 resume 保存了截断前路径，可直接核验，未从最终模型反推。','原估计器与训练核心未发现本轮相关的确凿机制 bug。SI strength=0 的研究适配禁用无效路径工作，但原非零基线未改动。','共享主干 T0 有效覆盖率 EWC=.006595，MAS=.294922，SI=.178149；这些是分布描述，不能单独解释精度。SI 平均净位移平方/damping 为约 1e-4，历史各阶段路径重算误差为0。', '\n## 主表（test；全部为0–1数值）','|版本|最终mAP|宏AUROC|新类首次AP|F|BWT|','|---|---:|---:|---:|---:|---:|']
 for r in tests:lines.append('|'+r['label']+'|'+'|'.join(f"{r[k]:.6f}" if r[k] is not None else '' for k in ['final_AP','macro_AUROC','first_new_AP','F','BWT'])+'|')
 lines+=['\n## 受控强度干预与解释']
 for m,d in decisions.items():
  if d['status']!='COMPLETED':lines.append(f"{m}: 技术失败，不能给出完成结论：{d.get('error')}");continue
  b=d['baseline'];best=d['best_strength'];v=best['metrics'];closed=d['dev_gap_fraction_closed'];lines.append(f"{m}: dev 选中 strength={best['strength']:g}；最终 dev mAP 改变 {(v['final_AP']-b['final_AP'])*100:+.3f} pp；相对预先选定MAS参照的原dev差距闭合 {closed*100:.1f}% 。" if closed is not None else f"{m}: 原dev差距非正，不定义闭合百分比。")
  lines.append(d['mechanism_reason'])
  rb=next((r for r in tests if r['run_id']==RUNS[m].name),None);rt=next((r for r in tests if r['run_id']==best['run_id']),None)
  if rb and rt:
   lines.append(f"冻结后 test：调强相对原版最终mAP {(rt['final_AP']-rb['final_AP'])*100:+.3f} pp，首次新类AP {(rt['first_new_AP']-rb['first_new_AP'])*100:+.3f} pp，宏AUROC {(rt['macro_AUROC']-rb['macro_AUROC'])*100:+.3f} pp。")
   for src in ['native_2d','native_3d']:lines.append(f"{src} 旧共享病最终AP差 {(rt[src+'_AP_final']-rb[src+'_AP_final'])*100:+.3f} pp；相对各自首次学习的平均AP变化差 {(rt[src+'_AP_change']-rb[src+'_AP_change'])*100:+.3f} pp。")
  mechanism=next((x for x in d['runs'] if x['variant']=='sqrt'),None)
  if mechanism:
   mv=mechanism['metrics'];mt=next(r for r in tests if r['run_id']==mechanism['run_id']);adv=mv['final_AP']>v['final_AP'] and mechanism['eligible']
   lines.append(f"EWC平方根变体相对合理调强版：dev mAP {(mv['final_AP']-v['final_AP'])*100:+.3f} pp，test mAP {(mt['final_AP']-rt['final_AP'])*100:+.3f} pp。{'只形成单seed候选，须读逐来源代价。' if adv else '未满足优于合理调强版的开发标准，不认定迁移成功。'}该对照属于已有分布变换的适配，保留原Fisher估计器及多锚点。")
 lines+=['\n## 未排除的解释与边界','rho仅在稀疏时点或100步独立探针测量，量级接近不代表梯度方向或Adam更新作用相同。EWC平方根变换保持重要性总量，不保证实际保护力度保持。','历史EWC多锚点在T2/T3起点有非零恢复力，本轮未将其与分配变化捆绑；其独立作用仍未解决。MAS同时覆盖当前输入上已见但未监督、甚至该来源不适用的输出；这里没有改变覆盖范围，不能断言这是优势原因。','首次学习值与后续变化并列于source_retention.csv；最终T3新类change留空。全部四个旧共享疾病均列出CXR/CT AP与AUROC，不能以低初学/少下降宣称保持更好。','CXR阳性富集时AP可能接近上限；source_metrics.csv附有效正负样本及low_support，低支持单元不能承担方法优势结论。未做新增bootstrap或多seed显著性推断。','硬件型号和CUDA_VISIBLE_DEVICES见可比性清单；跨GPU耗时不能当算法速度对照。完整权重、状态与预测路径见run_inventory.csv，ZIP只含轻量材料。','下一轮最多对本轮选中的一个有效候选及其合理调强对照增加一个seed；若没有有效候选，先决定未决的锚点或输出覆盖问题，不继续自动搜索。']
 (STUDY/'findings.md').write_text('\n\n'.join(lines)+'\n')
 budget=read(STUDY/'budget.json') if (STUDY/'budget.json').exists() else {'sequences':[]};assert len(budget['sequences'])<=10
 completed=all(d['status']=='COMPLETED' for d in decisions.values())
 write(STUDY/'analysis/completion.json',dict(status='COMPLETED' if completed else 'FAILED',candidate_frozen=True,finished_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),new_sequences=len(budget['sequences']),T0_rebuilds=0,technical_failures=[d for d in decisions.values() if d['status']!='COMPLETED']))
 z=package(final=True);write(STUDY/'analysis/package.json',z)
if __name__=='__main__':main()
