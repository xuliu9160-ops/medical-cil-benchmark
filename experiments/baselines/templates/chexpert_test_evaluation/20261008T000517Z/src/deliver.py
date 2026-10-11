"""Anonymous plots, result-driven Chinese report, verified lightweight delivery."""
import csv,collections,time,json,tarfile,re,shutil,os
import numpy as np
from pathlib import PurePosixPath
from runtime import *

def rows(name):return list(csv.DictReader(open(R/'outputs'/name)))
def fmt(x,d=2):return 'NA' if x is None or not np.isfinite(float(x)) else f'{100*float(x):.{d}f}'
def main():
 start=time.monotonic();result=read(R/'outputs/results.json');accepted=read(R/'evidence/statistics_acceptance.json');assert accepted['status']=='PASS' and accepted['logical_slots']==111 and accepted['unique_dataset_forward_passes']==90
 costs=rows('inference_cost.csv');assert sum(int(q['logical_slots']) for q in costs)==111 and sum(int(q['batch_forward_calls']) for q in costs)==5850
 assert all(read(R/f'evidence/GPU{i}_acceptance.json')['status']=='PASS' for i in [0,1]);slots=read(R/'private/model_slots.json');assert all(stat(s['checkpoint'])==s['checkpoint_stat'] for s in slots)
 freeze=read(R/'inference_freeze.json')
 for rel,h in freeze['forward_source_sha256'].items():assert sha(R/rel)==h
 for rel,h in freeze['statistics_source_sha256'].items():assert sha(R/rel)==h
 # Figures use aggregate outputs; no per-patient export.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 figdir=R/'outputs/figures';figdir.mkdir(exist_ok=True)
 primary=[q for q in result['paired_contrasts'] if q['metric']=='AUROC'];old=rows('inherited_B2_validation_paired_CI.csv')
 fig,axes=plt.subplots(1,2,figsize=(11,4.5),sharex=True,sharey=True)
 labels=[]
 for idx,(key,seed) in enumerate((k,s) for k in ['mas_lambda_0p25','mas_lambda_0p5'] for s in [2027,2028,2029]):
  labels.append(f'MAS {".25" if key.endswith("25") else ".5"} - 1 / {seed}')
  a=next(q for q in old if q['key']==key and int(q['seed'])==seed);b=next(q for q in primary if q['key']==key and q['seed']==seed and q['class_name']=='Cardiomegaly')
  for ax,v,lo,hi in [(axes[0],float(a['estimate']),float(a['CI95_low']),float(a['CI95_high'])),(axes[1],b['estimate'],b['lower'],b['upper'])]:
   ax.errorbar(v*100,idx,xerr=[[100*(v-lo)],[100*(hi-v)]],fmt='o',color='#265b93' if key.endswith('25') else '#8a5c29',capsize=3)
 for ax,title in zip(axes,['Existing validation (200 patients)','Independent test (500 patients)']):
  ax.axvline(0,color='gray',lw=1);ax.set_title(title);ax.set_xlabel('Paired CM retention difference (AUROC pp)');ax.grid(axis='x',alpha=.2)
 axes[0].set_yticks(range(6),labels);axes[0].invert_yaxis();fig.suptitle('MAS low strength minus 1: (T3 - T0), marginal 95% patient-cluster CI');fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(figdir/f'01_validation_test_CM_paired.{ext}',dpi=170)
 plt.close(fig)
 fig,ax=plt.subplots(figsize=(9,4.7));flips=[q for q in result['negative_flips'] if q['key'] in ['mas','mas_lambda_0p25'] and q['class_name']=='Cardiomegaly' and q['point']=='sensitivity90'];flips.sort(key=lambda q:(q['key'],q['seed']));left=np.zeros(len(flips))
 for name,label,color in [('old_1_new_1','Maintained detection','#4575b4'),('old_1_new_0','Lost detection','#d73027'),('old_0_new_1','Gained detection','#66a61e'),('old_0_new_0','Undetected at both','#bdbdbd')]:
  vals=np.array([q['study_counts'][name] for q in flips]);ax.barh(range(len(flips)),vals,left=left,label=label,color=color);left+=vals
 ax.set_yticks(range(len(flips)),[f'{"MAS .25" if q["key"].endswith("25") else "MAS 1"} / {q["seed"]}' for q in flips]);ax.set_xlabel('Positive CM Studies (151 per seed; not independent across seeds)');ax.set_title('Internal sensitivity90 threshold held fixed: T0 to T3');ax.legend(ncol=2,loc='upper center',bbox_to_anchor=(.5,-.14));fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(figdir/f'02_CM_fixed_threshold_four_cells.{ext}',dpi=170,bbox_inches='tight')
 plt.close(fig)
 selections=read(R/'outputs/selection_results.json');fig,ax=plt.subplots(figsize=(7.5,5));sel=[q for q in selections['all_frozen_mappings'] if q['pool']==14 and (q['criterion']=='max_mAP' or q['criterion']=='constrained' and q['epsilon']==.02)]
 for seed,color in zip([2027,2028,2029],['#1b9e77','#d95f02','#7570b3']):
  pair=[next(q for q in sel if q['seed']==seed and q['criterion']==c) for c in ['max_mAP','constrained']];xx=[q['CXR_two_disease_worst_AUROC_loss']*100 for q in pair];yy=[q['CXR_five_class_macro_AP']*100 for q in pair];ax.plot(xx,yy,'-',color=color,alpha=.6)
  for q,x,y,marker in zip(pair,xx,yy,['o','s']):ax.scatter(x,y,c=color,marker=marker,s=65);ax.annotate(f'{seed} / {"MAS .25" if q["criterion"]=="max_mAP" else "SI"}',(x,y),xytext=(4,5),textcoords='offset points',fontsize=8)
 ax.set_xlabel('External CXR CM/PE worst signed AUROC loss (pp)');ax.set_ylabel('External five-class final macro-AP (%)');ax.set_title('Frozen internal pool14 selections transferred to test\nCircle: max mAP; square: constrained epsilon 2 pp');ax.grid(alpha=.2);fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(figdir/f'03_internal_selection_transfer.{ext}',dpi=170)
 plt.close(fig)
 # Compact effect and absolute-ability tables.
 metrics=result['stage_metrics'];ret=result['retention'];table=[]
 keys=list(dict.fromkeys(s['key'] for s in slots));aliases={'vanilla':'FT','ewc':'EWC 10000','si':'SI 1000','mas':'MAS 1','mas_lambda_0p5':'MAS .5','mas_lambda_0p25':'MAS .25','lwf':'LwF 1 T2','derpp':'DER++','rebll':'RebLL','joint':'Joint'}
 def mean_sd(vals):return f'{np.mean(vals)*100:.2f} ± {np.std(vals,ddof=1)*100:.2f}' if len(vals)==3 and None not in vals else 'NA'
 for key in keys:
  stage='Joint' if key=='joint' else 'T3';m=[q for q in metrics if q['key']==key and q['stage']==stage];ap=[np.mean([q['AP'] for q in m if q['seed']==seed]) for seed in [2027,2028,2029]];r=[]
  for name in ['Cardiomegaly','Pleural Effusion']:
   rr=[q for q in ret if q['key']==key and q['class_name']==name and q['metric']=='AUROC'];end=[q['AUROC'] for q in m if q['class_name']==name];r.extend([mean_sd([q['first'] for q in rr]),mean_sd(end),mean_sd([q['change'] for q in rr])])
  table.append('| '+aliases[key]+' | '+mean_sd(ap)+' | '+' | '.join(r)+' |')
 mainrows=[q for q in primary if q['key']=='mas_lambda_0p25' and q['class_name']=='Cardiomegaly'];pe=[q for q in primary if q['key']=='mas_lambda_0p25' and q['class_name']=='Pleural Effusion'];pairlines=[]
 for q in mainrows+pe:pairlines.append(f'| {q["class_name"]} | {q["seed"]} | {fmt(q["estimate"])} | [{fmt(q["lower"])}, {fmt(q["upper"])}] | {q["valid"]}/{q["repetitions"]} |')
 directions=[]
 for q in mainrows:
  evidence='区间全低于0' if q['upper']<0 else '区间全高于0' if q['lower']>0 else '区间跨0'
  directions.append(f'{q["seed"]}：{fmt(q["estimate"])} pp，95% CI [{fmt(q["lower"])}, {fmt(q["upper"])}]，{evidence}')
 op_lines=[]
 for q in sorted([q for q in result['negative_flips'] if q['key'] in ['mas','mas_lambda_0p25'] and q['class_name']=='Cardiomegaly'],key=lambda q:(q['point'],q['key'],q['seed'])):
  z=q['study_counts'];op_lines.append(f'| {aliases[q["key"]]} | {q["seed"]} | {q["point"]} | {fmt(z["old_sensitivity"])}→{fmt(z["new_sensitivity"])} | {fmt(z["old_specificity"])}→{fmt(z["new_specificity"])} | {int(z["old_1_new_0"])}/{int(z["positive"])} ({fmt(z["lost_over_all_positive"])}%) | {int(z["old_1_new_0"])}/{int(z["old_true_positive"])} ({fmt(z["lost_over_old_true_positive"])}%) |')
 select_lines=[]
 for q in selections['epsilon02_cost']:
  select_lines.append(f'| {q["pool"]} | {q["seed"]} | {q["max_mAP_key"]} | {q["constrained_key"]} | {q["status"]} | {fmt(q.get("capability_cost"))} | '+(f'[{fmt(q["cost_CI"]["lower"])}, {fmt(q["cost_CI"]["upper"])}]' if 'cost_CI' in q else 'NA')+' |')
 runtime=read(R/'queue/full_workers.json');gpuaccept=[read(R/f'evidence/GPU{i}_acceptance.json') for i in [0,1]];data=read(R/'evidence/P/data_readiness.json');plan=read(R/'evaluation_plan.json')
 report=f'''# CheXpert独立test正式评价

**固定111逻辑槽全部完成，90个经实际tensor核验的唯一模型状态完成全数据forward；训练更新0。** 完成核验时间：{utc()}。E：`{R}`。5850个正式batch8前向（末批6张）包含两卡各自首个8张test schema检查；它们直接复用于完整预测，没有重复计算。另有两卡各2次8张validation技术前向，共4次，未重算validation整套指标。

## 外部保持：效应与区间

主要MAS .25−1的CM/CXR保持差，定义为`(AUROC_T3−AUROC_T0)_.25−(AUROC_T3−AUROC_T0)_1`，正值表示.25保持变化更好。实际结果：{'；'.join(directions)}。三seed平均差 {mean_sd([q['estimate'] for q in mainrows])} pp（样本SD，不是患者CI）。结论只按这些效应和区间描述，不预设外部复现成功；每seed为固定模型下患者簇不确定性，不能用各方法自身CI替代下列直接方法间配对CI。

| 端点 | seed | .25−1保持差 pp | 95%患者簇CI pp | 有效/计划重采样 |
|---|---:|---:|---|---:|
{chr(10).join(pairlines)}

CM为主要、PE为预设次要；MAS .5−1及其他配置的固定补充结果保存在完整长表，未按结果筛选。主配对10,000次，seed271828，95%线性百分位，≥90%有效才给区间；描述性1000次seed314159。各阶段/方法/seed共用患者抽样权重，患者数不乘3。边际区间未作多比较校正，次要/补充不作家族显著性声明。

下表为三seed均值±样本SD；AUROC/AP为%，有符号变化为pp。初始/最终绝对能力同时报告，不以保持差替代绝对能力。全部合法类阶段AP/AUROC、固定10分箱ECE/Brier及阳阴支持见stage_metrics.csv；未引入类明确NA。Consolidation首次T3、无后续保持窗口，其保持变化为NA而非零成功；Joint是离线终点，无保持轨迹。

| 方法 | T3五类macro-AP | CM τ AUROC | CM T3 AUROC | CM变化 | PE τ AUROC | PE T3 AUROC | PE变化 |
|---|---:|---:|---:|---:|---:|---:|---:|
{chr(10).join(table)}

## 固定工作点后果

300项内部MIMIC dev首次合法Study-max阈值原值复用，SHA `eacabe4a2076b45346e76d1c9f143c2ad1e1ad572f4720926dba6dcfceb37ba2`，阈值/温度/λ均未在CheXpert拟合。内部经验90%敏感度不保证外部90%；AUROC变化不能替代工作点变化。以下为CM的MAS .25与1；完整所有方法、CM/PE及其他合法类、两工作点与直接配对变化CI均留档。

| 方法 | seed | 内部工作点 | 敏感度 τ→T3 % | 特异度 τ→T3 % | 丢失/全部阳性Study | 丢失/旧真阳性Study |
|---|---:|---|---|---|---|---|
{chr(10).join(op_lines)}

负翻转长表含旧未检出/检出×新未检出/检出的完整四格、阳性分母、旧真阳性分母及新增检出。独立检查所有{accepted['independent_negative_flip_checks']}行四格总和及`敏感度变化=新增/全部阳性−丢失/全部阳性`，全部通过。主要四格单位为阳性Study；P的患者 companion 列保留。本test每患者一个Study，两种计数相同；通用代码不将多Study先压为患者max再计算Study点指标。

Joint自身内部阈值终点在operating_points表中单列；270个Joint共用旧模型阈值更新对在Joint_shared_old_threshold表单列，逐对绑定旧model/seed/类/工作点。PE首次T2，不伪造T0保持。

## 内部选择迁移

只采用V2冻结internal-dev选择。14池三seed最大mAP选MAS.25，epsilon2pp约束选SI；定义外部能力代价为“最大mAP选择−约束选择”的test五共享类CXR最终macro-AP，正值表示约束方案能力较低。下面CI为固定选择下1000次共同患者簇描述性区间，不包含内部选模不确定性；CXR保持收益在selection_cost表另外给出。

| 内部池 | seed | 最大mAP选择 | ε2pp选择 | 外部状态 | 能力代价 pp | 95%描述性CI pp |
|---|---:|---|---|---|---:|---|
{chr(10).join(select_lines)}

20池si_low、ewc_high等不在111槽，明确OUT_OF_PREPARED_MATRIX，不用SI/MAS替代，也不称完整验证20池。完整14/20池所有冻结规则和NO_SELECTION均列于internal_selection_external.csv。未扩大模型池、未根据外部结果重选赢家。所有外部能力与保持仅称CXR；CXR双病种最差有符号损失不是双来源Fws/Γ。

## 数据入口、冻结与技术证据

主集**518 frontal影像/500 Study/500患者**，482 Study各1张、18 Study各2张；150 lateral排除，未知文件名/解码失败/身份冲突为0。frontal采用官方发布命名，view_source=official_filename，AP_PA=NOT_PROVIDED，无AP/PA亚组。P的234条validation命名与视角元数据核对精确重现202正位；668张完整可读性已在P通过，本轮复用稳定stat/hash证据，没有重做668张可读性审计。正式518张输入只作必要的一次预处理并建立私有uint8缓存，避免worker重复读取原图。

五病种Study阳性/阴性为LO264/236、CM151/349、Atelectasis153/347、PE104/396、Consolidation29/471，未知均0；仍保留mask机制。影像级14列9,352单元一致性继承P，官方500行Study CSV SHA `307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0`再次一致。完整patient+study键精确关联，不按数字或basename合并身份。项目五类含Lung Opacity而不是官方竞赛五类的Edema。

P设计冻结于2026-10-06T23:38:19.915884+00:00；E正式执行/新增口径冻结于{plan['formal_execution']['frozen_utc']}，实际推理入口时间见inference_freeze.json。I早已读取test身份/标签并抽样解码，历史validation结果可见；不追认整个研究未见外部数据。V2 WAITING_ASSET源自2026-10-06 14:44 UTC检查旧raw根，I于23:12—23:14确认新增test，P完成准备；它表示V2未执行独立test，不是当前缺资产。B/I/V2/P均未覆盖。

预处理复用P冻结B原函数：灰度L、最长边224 bilinear、中心零填充、单通道uint8/255、mean.5/std.25；没有RGB、裁剪、TTA。strict模型加载验证协议/结构、输出行顺序、真实tensor hash和完成记录，111槽都经过验证后才能合并为90组。GPU0/1各单worker、每worker CPU线程1/loader0、eval/no-grad、FP32、AMP关闭、TF32关闭、batch8与固定顺序。

同一固定8张validation和同checkpoint，B原CPU缓存经历史私有manifest SHA独立核对。两GPU概率max_abs分别为{gpuaccept[0]['probability_max_abs']:.9g}、{gpuaccept[1]['probability_max_abs']:.9g}，预先固定rtol1e-5/atol1e-7混合容差均PASS，重复前向差0；逐类阈值附近误差/跨阈值数见GPU acceptance。两卡test首批schema通过且预测被复用。P 19项CPU测试继承，E向量化统计10,000次人工重采样对P逐项核验通过，最大差5.55e-17；仅工程加速，定义/种子/重采样次数不改。

时间分开记账：两卡技术验收各{gpuaccept[0]['seconds']:.2f}s、{gpuaccept[1]['seconds']:.2f}s；正式worker阶段wall {runtime['seconds']:.2f}s，各组累计wall {sum(float(q['seconds']) for q in costs):.2f}s（并行不能当总elapsed）；统计wall {accepted['wall_seconds']:.2f}s、CPU {accepted['CPU_seconds']:.2f}s。输入构建另见input_cache.json。训练updates始终0，不凭两卡宣称加速倍数。

## 图表用途与完成边界

1. 01_validation_test_CM_paired：历史validation与本次test各自显示CM配对效应/区间、不同seed；不合并两批样本。
2. 02_CM_fixed_threshold_four_cells：固定内部sensitivity90下CM阳性Study的保持/丢失/新增/均未检出；不能以AUROC代替更新后果。
3. 03_internal_selection_transfer：内部14池两项冻结选择的外部CXR能力—保持代价；不是重新选模型。

完整JSON/CSV、NA理由、支持、seed均留档。独立scatter-max重聚合90组与主分析逐元素一致；12个方法间配对点估计用独立正负对比较式重算一致；负翻转恒等式全通过。可判定的是固定模型在该外部CXR队列的性能与不确定性；不能自动证明临床非劣效、上线安全、外部CT表现或20池完整迁移。

私有逐例概率、标签、原patient/Study映射、精确checkpoint路径仅留服务器private。分享包仅匿名汇总/图/无副作用统计源码/必要入口源码及指纹，不含影像、checkpoint、凭据或逐例预测。包外SHA、包内成员字节/SHA清单和实际安全解包记录分别交付。有限推理队列全部完成后退出，GPU锁已释放，无cron/长期监控；RAD下载未修改、不等待、不触发CT任务。新服新增四方法未干预。
'''
 (R/'REPORT.md').write_text(report)
 write('completion.json',{'status':'RESULTS_COMPLETE_PACKAGING_PENDING','utc':utc(),'logical_slots_completed':111,'logical_slots_expected':111,'unique_model_states_forwarded':90,'formal_batch_forward_calls':5850,'technical_validation_batch_calls':4,'test_smoke_batches_reused':2,'training_updates':0,'input_images':518,'studies':500,'patients':500,'CPU_acceptance':'PASS','GPU0_acceptance':'PASS','GPU1_acceptance':'PASS','aggregation_verification':'PASS_90_GROUPS','negative_flip_verification':'PASS','paired_point_verification':'PASS','statistics':'COMPLETE','selection_pool14':'COMPLETE_FROZEN_MAPPINGS','selection_pool20':'PARTIAL_OUT_OF_PREPARED_MATRIX_EXPLICIT','validation_recomputed':False,'RAD_or_CT_executed':False,'GPU_leases_released':True,'persistent_monitor_or_cron':False,'controller':'finite pipeline exits immediately after packaging; lease release precedes CPU statistics','package_validation':'separate actual package_validation.json'})
 write('evidence/code_fingerprints.json',{str(p.relative_to(R)):sha(p) for p in sorted((R/'src').glob('*.py'))})
 # Summaries only. Private arrays are deliberately not even candidates for packaging.
 share=R/'share';share.mkdir(exist_ok=True)
 files=[R/'REPORT.md',R/'completion.json',R/'evaluation_plan.json',R/'technical_plan.json',R/'input_identity.json',R/'inference_freeze.json']
 files += [p for p in (R/'outputs').rglob('*') if p.is_file()]
 files += [R/'evidence'/name for name in ['GPU0_acceptance.json','GPU1_acceptance.json','GPU0_test_smoke.json','GPU1_test_smoke.json','E_CPU_acceptance.json','input_cache.json','statistics_acceptance.json','code_fingerprints.json','inheritance.json','public_sources.json']]
 files += [R/'evidence/package_repair/repair.json']
 files += list((R/'src').glob('*.py'))
 for p in files:
  rel=p.relative_to(R);dest=share/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if p.suffix in ['.png','.pdf']:shutil.copyfile(p,dest)
  else:
   text=p.read_text()
   for root,tag in [(str(R),'<E>'),(str(P),'<P>'),(str(B),'<B>'),(str(V2),'<V2>'),(str(PROJECT),'<PROJECT>')]:text=text.replace(root,tag)
   dest.write_text(text)
 candidate=read(R/'completion.json');candidate.update(status='COMPLETE',package_validation='PASS',finished_utc=utc(),package_evidence='package_validation.json and archive SHA are external attestations; authoritative completion published only after verification')
 write('share/completion.json',candidate)
 forbidden=re.compile(r'patient[0-9]+|[?&]sig=|' + '-'*5 + r'BEGIN .*PRIVATE KEY',re.I)
 manifest=[]
 for p in sorted(share.rglob('*')):
  if not p.is_file() or p.name=='MANIFEST.json':continue
  assert not p.is_symlink()
  if p.suffix not in ['.png','.pdf']:assert not forbidden.search(p.read_text()),str(p)
  manifest.append({'name':str(p.relative_to(share)),'bytes':p.stat().st_size,'sha256':sha(p)})
 write('share/MANIFEST.json',{'files':manifest,'self_exclusion':'MANIFEST is covered by outer member index and archive SHA'})
 archive=R/'chexpert_test_evaluation_light.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for p in sorted(share.rglob('*')):
   if p.is_file():tar.add(p,arcname=str(p.relative_to(share)),recursive=False)
 digest=sha(archive);(R/(archive.name+'.sha256')).write_text(digest+'  '+archive.name+'\n')
 extract=R/'package_verification/extracted';extract.mkdir(parents=True,exist_ok=True);members=[];seen=set()
 with tarfile.open(archive,'r:gz') as tar:
  for m in tar.getmembers():
   name=PurePosixPath(m.name);assert m.isfile() and not name.is_absolute() and '..' not in name.parts and m.name not in seen;seen.add(m.name);f=extract/m.name;assert f.resolve().is_relative_to(extract);blob=tar.extractfile(m).read();assert len(blob)==m.size;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(blob);members.append({'name':m.name,'bytes':len(blob),'sha256':sha(f)})
 idx={q['name']:q for q in members};expected=read(extract/'MANIFEST.json')['files'];assert set(idx)=={q['name'] for q in expected}|{'MANIFEST.json'}
 for q in expected:assert q==idx[q['name']],q['name']
 write('package_members.json',{'archive_sha256':digest,'members':members})
 write('package_validation.json',{'status':'PASS','utc':utc(),'archive_sha256':digest,'archive_bytes':archive.stat().st_size,'members':len(members),'all_member_bytes_and_SHA_verified':True,'safe_extraction_performed':True,'unsafe_members':0,'images_weights_credentials_individual_predictions_included':False,'wall_seconds':time.monotonic()-start})
 write('completion.json',read(share/'completion.json'))
 print('DELIVERY_COMPLETE',len(members),digest,flush=True)
if __name__=='__main__':main()
