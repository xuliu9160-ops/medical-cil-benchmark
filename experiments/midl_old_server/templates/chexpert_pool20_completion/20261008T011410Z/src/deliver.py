"""Aggregate-only report, plots and verified package. Completion is published last."""
import csv,time,shutil,re,tarfile,fcntl,statistics
from pathlib import PurePosixPath
import numpy as np
from locations import *

def rows(n):return list(csv.DictReader(open(R/'outputs'/n)))
def pp(x):return 'NA' if x is None else f'{100*float(x):.2f}'
def ci(d):return f'[{pp(d.get("lower"))}, {pp(d.get("upper"))}]'

def main():
 start=time.monotonic();assert read(R/'evidence/final_independent_acceptance.json')['status']=='PASS';accepted=read(R/'evidence/statistics_acceptance.json');assert accepted['status']=='PASS' and accepted['main_mappings_available']==6
 inf=read(R/'evidence/inference_completion.json');assert inf['status']=='COMPLETE' and inf['GPU_released']
 lease=(COORD/'gpu1.lock').open('r+');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB);fcntl.flock(lease,fcntl.LOCK_UN);lease.close()
 costs=rows('inference_cost.csv');assert len(costs)==12 and sum(int(x['batch_forward_calls']) for x in costs)==585 and sum(q['origin']=='E_REUSE' for q in costs)==3
 frozen=read(R/'freeze.json')
 for p,h in frozen['files'].items():assert sha(R/p)==h,p
 result=read(R/'outputs/results.json');sel=result['primary_selections'];pair=result['winner_retention_contrasts'];cost=result['selection_cost'];summary=result['cost_three_seed'][0]
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 figures=R/'outputs/figures';figures.mkdir(exist_ok=True)
 fig,axes=plt.subplots(1,2,figsize=(10,4))
 for ax,field,title in zip(axes,['capability_cost','CXR_retention_benefit'],['CXR macro-AP cost (max-mAP minus constrained)','CXR worst-loss benefit (max-mAP minus constrained)']):
  for i,q in enumerate(cost):
   interval=q['cost_CI' if field=='capability_cost' else 'benefit_CI'];v=q[field];ax.errorbar(v*100,i,xerr=[[100*(v-interval['lower'])],[100*(interval['upper']-v)]],fmt='o',capsize=4,color='#235c87')
  ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(3),[str(q['seed']) for q in cost]);ax.set_xlabel('Percentage points; descriptive 95% CI');ax.set_title(title,fontsize=10);ax.grid(axis='x',alpha=.25)
 fig.suptitle('Frozen internal pool-20 choices: external CXR consequences');fig.tight_layout()
 for ext in ['png','svg','pdf']:fig.savefig(figures/f'01_pool20_choice_tradeoff.{ext}',dpi=170)
 plt.close(fig)
 fig,axes=plt.subplots(1,2,figsize=(10,4),sharex=True)
 for ax,name in zip(axes,['Cardiomegaly','Pleural Effusion']):
  for i,q in enumerate(q for q in pair if q['class_name']==name):
   v=q['estimate'];ax.errorbar(v*100,i,xerr=[[100*(v-q['lower'])],[100*(q['upper']-v)]],fmt='o',capsize=4,color='#756039')
  ax.axvline(0,color='gray',lw=1);ax.set_yticks(range(3),['2027','2028','2029']);ax.set_title(name);ax.set_xlabel('Constrained minus max-mAP retention change (AUROC pp)');ax.grid(axis='x',alpha=.25)
 fig.suptitle('Descriptive paired retention contrasts: 10,000 patient-cluster draws');fig.tight_layout()
 for ext in ['png','svg','pdf']:fig.savefig(figures/f'02_pool20_retention_pairs.{ext}',dpi=170)
 plt.close(fig)
 table='\n'.join(f"|{q['seed']}|{q['criterion']}|{q['key']}|{q['provenance']}|{pp(q['CXR_five_class_macro_AP'])}|{pp(q['CM_first_AUROC'])}→{pp(q['CM_final_AUROC'])}|{pp(q['CM_retention_change'])}|{pp(q['PE_first_AUROC'])}→{pp(q['PE_final_AUROC'])}|{pp(q['PE_retention_change'])}|{pp(q['CXR_two_disease_worst_AUROC_loss'])}|" for q in sel)
 ct='\n'.join(f"|{q['seed']}|{q['max_mAP_key']}|{q['constrained_key']}|{pp(q['capability_cost'])}|{ci(q['cost_CI'])}|{pp(q['CXR_retention_benefit'])}|{ci(q['benefit_CI'])}|" for q in cost)
 pt='\n'.join(f"|{q['seed']}|{q['class_name']}|{pp(q['estimate'])}|{ci(q)}|{q['valid']}/{q['repetitions']}|" for q in pair)
 flips=[q for q in rows('selected_negative_flips.csv') if q['class_id'] in ['1','10'] and q['status']=='AVAILABLE']
 ft='\n'.join(f"|{q['key']}|{q['seed']}|{q['class_name']}|{q['point']}|{pp(q['study_counts_old_sensitivity'])}→{pp(q['study_counts_new_sensitivity'])}|{pp(q['study_counts_old_specificity'])}→{pp(q['study_counts_new_specificity'])}|{q['study_counts_old_1_new_1']}/{q['study_counts_old_1_new_0']}/{q['study_counts_old_0_new_1']}/{q['study_counts_old_0_new_0']}|{pp(q['study_counts_lost_over_all_positive'])}|{pp(q['study_counts_lost_over_old_true_positive'])}|" for q in flips)
 ss='\n'.join(f"- {q['class_name']}：三seed保持差均值 {pp(q['estimate']['mean'])} ± {pp(q['estimate']['sample_SD'])} pp。" for q in result['paired_three_seed'])
 report=f'''# 内部20池两项主选择的CheXpert独立test补充

**六项主选择外部评价全部完成：新增12个逻辑阶段槽，其中3个T0复用E，9个唯一状态新增完整数据forward，共585个batch；新增训练updates为0。** 结果审计时间：{accepted['utc']}。X：`{R}`。主队列已退出，GPU已释放。

## 扩展候选池后，两项既定规则的实际取舍

选择锁来自V2内部dev（{read(R/'selection_mapping.json')['original_frozen_utc']}），规则固定为max_mAP与ε=0.02约束选择，公式、可行性、tie及赢家均原样继承。2027为si_low→si，2028为MAS.25→si，2029为si_low→ewc_high。si_low为SI c=300、ewc_high为EWC λ=30000。没有扫描20个候选的外部表现，也没有按外部结果重选。

下表AP/AUROC单位为%，变化/损失为pp。CM首次T0、PE首次T2。损失为首次AUROC−T3 AUROC，CXR两病种最差损失为max(CM损失,PE损失)，保留有符号值，不截零。

|seed|内部规则|配置|来源|T3五类macro-AP|CM初始→最终|CM变化|PE初始→最终|PE变化|CXR最差损失|
|---|---|---|---|---:|---|---:|---|---:|---:|
{table}

能力代价＝max_mAP赢家macro-AP−约束赢家macro-AP，正值表示约束选择能力较低。保持收益＝max_mAP赢家最差损失−约束赢家最差损失，正值表示约束选择保持更好。二者均为CXR指标，不是双来源Fws/Γ。

|seed|max_mAP赢家|约束赢家|能力代价pp|95%描述性CI|保持收益pp|95%描述性CI|
|---|---|---|---:|---|---:|---|
{ct}

三seed能力代价均值±样本SD为 {pp(summary['capability_cost']['mean'])} ± {pp(summary['capability_cost']['sample_SD'])} pp；保持收益为 {pp(summary['CXR_retention_benefit']['mean'])} ± {pp(summary['CXR_retention_benefit']['sample_SD'])} pp。SD使用ddof=1，不是患者CI。

## 描述性CM/PE配对保持对比

对比严格为`(AUROC_T3−AUROC_tau)_约束赢家 − (AUROC_T3−AUROC_tau)_最大mAP赢家`。正值表示约束赢家保持更好。每seed独立报告固定模型下的患者簇区间，比较两端使用同一重采样权重；不以两个独立区间代替差的区间。

|seed|病种|约束−最大mAP保持差pp|95%描述性配对CI|有效/计划重采样|
|---|---|---:|---|---|
{pt}

{ss}

新增比较是E结果可见后、按用户固定定义安排的描述性补充，不属于原MAS .25/.5对MAS1主端点，不作多重检验后总体显著性或临床非劣效声明。图01显示能力代价与保持收益的取舍；图02显示CM/PE效应及其患者簇不确定性。

## 固定工作点与负翻转

本轮仅新增3个winner/seed×CM/PE×sensitivity90/Youden＝12项关联，全部AVAILABLE。CM的6项严格核验同T0 tensor、结构/输出行、dev输入/预处理和逐例预测/标签/mask一致后，原值引用B阈值；同时用原函数重算校验数值相同。PE的6项来自对应新key T2内部MIMIC dev，以原manifest/sample_id精确映射、显式AP/PA有效标签、Study内max probability，按B原`thresholds`函数生成。CM内部支持为915 Study，PE为1205 Study。没有使用V2的image/volume阈值，也未用CheXpert概率/标签生成或校准阈值。

原300项CSV保持SHA `eacabe4a2076b45346e76d1c9f143c2ad1e1ad572f4720926dba6dcfceb37ba2`。LO/Atelectasis/Consolidation仅报告合法AP/AUROC/ECE/Brier和支持；新增key这些工作点为OUT_OF_SCOPE，不扩充阈值。Consolidation首次T3，无保持窗口，保持变化NA而非零成功。

四格顺序为旧新均检出/丢失检出/新增检出/旧新均未检出；分母为阳性Study（CM151、PE104）。两个丢失率分别除以全部阳性和旧真阳性；完整表含明确分母和10,000次配对变化CI。内部sensitivity90不保证外部达到90%，AUROC稳定不能替代工作点安全结论。

|配置|seed|病种|工作点|敏感度初始→最终%|特异度初始→最终%|四格|丢失/全部阳性%|丢失/旧真阳性%|
|---|---|---|---|---|---|---|---:|---:|
{ft}

## 输入、访问顺序与计算身份

完整继承E的518 frontal/500 Study/500患者（482 Study一张、18 Study两张），不增加侧位。官方文件名frontal、view_source=official_filename、AP_PA=NOT_PROVIDED；无AP/PA子组。已验缓存内容SHA、清单、顺序和518原图stat，未重复668张全量解码。五类正/负支持LO264/236、CM151/349、Atelectasis153/347、PE104/396、Consolidation29/471，未知0；通用unknown mask保持。Study是评价单位，患者作簇，多个Study不先压患者max。项目五类不等于含Edema的官方竞赛五类。

E test结果在本轮前已可见；新增对象来自此前冻结内部dev选择。新增模型/12阈值/映射/统计/入口封存时间为 {frozen['utc']}，SHA `{sha(R/'freeze.json')}`，早于任何新增外部forward；不追称整个研究未见过test。P精确来源沿E inheritance引用，B/I/V2/P/E原件未更改。旧V2 WAITING_ASSET仍是此前旧raw路径检查记录，不是当前缺资产判断。

沿E原灰度L、比例bilinear最长224、居中零填充224²、uint8/255、mean0.5/std0.25单通道输入。同环境/源码与GPU1 UUID复用E技术验收；E forward函数逐字抽取且模型源码指纹逐文件一致。FP32、eval、无梯度、无AMP/TF32，batch8末批6，CPU线程1、loader0。12个checkpoint均严格加载核验tensor、协议、结构及输出行；3个T0别名保留每个逻辑槽，9个状态每个65batch，schema检查全部复用正式输出，新增技术forward为0。

## 统计与独立验收

描述性能力代价/最差损失收益使用1000次(seed314159)；新增两赢家CM/PE保持对比和单模型CM/PE工作点变化使用10000次(seed271828)。患者总体仍为完整冻结500人，未知仅指标内mask；排序和重采样权重沿E。95%线性百分位，至少90%有效才给CI；所有阶段/方法两端配对共享权重。区间条件于固定已选模型，不含内部重选或训练随机性，三seed均值/SD另列，患者数不乘3。validation不合并、不重算。

独立验收：{accepted['aggregation_checks']}组图像→Study scatter-max重聚合、{accepted['paired_checks']}个方法间AUROC点差由正负两两比较重算、{accepted['flip_checks']}项四格与敏感度变化恒等式、{accepted['summary_checks']}项均值/样本SD重算，全部PASS。另以独立秩AP和正负两两AUROC重算六项主映射的macro-AP/最差损失及三个成本/收益点差，关联与数值均PASS。主映射6/6完成。E原54行全部规则仅机械补充已有覆盖，仍有{accepted['remaining_matrix_outside_auxiliary_rows']}项辅助映射为OUT_OF_PREPARED_MATRIX；不得称20池全部辅助规则已验证。

新增推理阶段wall {inf['seconds']:.2f}s（含模型装载/验证），统计wall {accepted['wall_seconds']:.2f}s、CPU {accepted['CPU_seconds']:.2f}s；CPU准备wall {read(R/'evidence/preparation.json')['seconds']:.2f}s。推理585batch、技术额外0、复用逻辑槽3与新增逻辑槽12分别记账；训练updates始终0。旧111槽未重跑，14池与原MAS主要结果按字节保留在inherited_E表。

## 交付与停止

完整匿名长表、三seed汇总、图及生成源码在outputs/src；真实逐例概率、标签身份引用与checkpoint精确路径仅服务器private/受限来源。分享包不含原图、checkpoint、逐例预测或凭据，内含成员字节/SHA；实际逐成员安全解包、包外SHA及package_validation单列。权威completion只在包验收PASS后发布。

可判定：本次两项固定内部选择的外部CXR能力/保持/工作点后果及固定模型患者区间。不可据此证明临床非劣效、上线安全、外部CT表现或20池所有辅助规则迁移。有限队列完成即退出；未操作RAD下载或开启CT，未干预新服、新方法、G1/S或任何训练线。本轮到此停止。
'''
 (R/'REPORT.md').write_text(report)
 code={str(p.relative_to(R)):sha(p) for p in (R/'src').glob('*.py')};write('evidence/final_code_fingerprints.json',code)
 # Package explicitly excludes original identifiers, per-image predictions, and all model artifacts.
 share=R/'share';share.mkdir(exist_ok=True);files=[R/'REPORT.md',R/'evaluation_plan.json',R/'selection_mapping.json',R/'input_identity.json',R/'freeze.json',R/'freeze.sha256']
 files += [p for p in (R/'outputs').rglob('*') if p.is_file()]+list((R/'src').glob('*.py'))
 files += [R/'evidence'/n for n in ['CPU_acceptance.json','inheritance.json','environment.json','preparation.json','inference_completion.json','statistics_acceptance.json','final_code_fingerprints.json','final_independent_acceptance.json']]
 for p in files:
  dest=share/p.relative_to(R);dest.parent.mkdir(parents=True,exist_ok=True)
  if p.suffix in ['.png','.pdf']:shutil.copyfile(p,dest)
  else:
   s=p.read_text()
   for path,tag in [(R,'<X>'),(E,'<E>'),(B,'<B>'),(V2,'<V2>'),(P,'<P>'),(PROJECT,'<PROJECT>')]:s=s.replace(str(path),tag)
   dest.write_text(s)
 completion={'status':'COMPLETE','results_verified_utc':accepted['utc'],'package_completion_candidate_utc':utc(),'new_logical_slots':12,'new_unique_model_states_forwarded':9,'reused_E_T0_logical_slots':3,'new_batch_forward_calls':585,'new_technical_forward_calls':0,'old_111_slots_rerun':0,'new_threshold_associations':12,'threshold_associations_available':12,'main_pool20_rules':2,'seeds':3,'main_mappings_complete':6,'auxiliary_rules_complete':False,'auxiliary_outside_matrix':accepted['remaining_matrix_outside_auxiliary_rows'],'images':518,'Studies':500,'patients':500,'training_updates':0,'GPU_released':True,'finite_queue_exited':True,'RAD_or_CT_run':False,'statistics_acceptance':'PASS','package_validation':'PASS; external package_validation.json and SHA attestation','publication_order':'authoritative completion published only after actual archive member validation'}
 write('share/completion.json',completion)
 forbidden=re.compile(r'patient[0-9]+|[?&]sig=|'+'-'*5+r'BEGIN .*PRIVATE KEY',re.I);manifest=[]
 for p in sorted(share.rglob('*')):
  if not p.is_file() or p.name=='MANIFEST.json':continue
  assert not p.is_symlink()
  if p.suffix not in ['.png','.pdf']:assert not forbidden.search(p.read_text()),str(p)
  manifest.append({'name':str(p.relative_to(share)),'bytes':p.stat().st_size,'sha256':sha(p)})
 write('share/MANIFEST.json',{'files':manifest,'self_exclusion':'MANIFEST covered by external member list and archive SHA'})
 archive=R/'chexpert_pool20_completion_light.tar.gz'
 with tarfile.open(archive,'w:gz') as tar:
  for p in sorted(share.rglob('*')):
   if p.is_file():tar.add(p,arcname=str(p.relative_to(share)),recursive=False)
 digest=sha(archive);(R/(archive.name+'.sha256')).write_text(digest+'  '+archive.name+'\n')
 extract=R/'package_verification/extracted';extract.mkdir(parents=True,exist_ok=True);members=[];seen=set()
 with tarfile.open(archive,'r:gz') as tar:
  for m in tar.getmembers():
   name=PurePosixPath(m.name);assert m.isfile() and not name.is_absolute() and '..' not in name.parts and m.name not in seen;seen.add(m.name);f=extract/m.name;assert f.resolve().is_relative_to(extract);blob=tar.extractfile(m).read();assert len(blob)==m.size;f.parent.mkdir(parents=True,exist_ok=True);f.write_bytes(blob);members.append({'name':m.name,'bytes':len(blob),'sha256':sha(f)})
 idx={q['name']:q for q in members};expected=read(extract/'MANIFEST.json')['files'];assert set(idx)=={q['name'] for q in expected}|{'MANIFEST.json'}
 for q in expected:assert q==idx[q['name']]
 assert read(extract/'completion.json')==completion
 write('package_members.json',{'archive_sha256':digest,'members':members})
 write('package_validation.json',{'status':'PASS','utc':utc(),'archive_sha256':digest,'bytes':archive.stat().st_size,'members':len(members),'all_member_bytes_and_SHA_verified':True,'safe_extraction_performed':True,'unsafe_members':0,'private_images_predictions_weights_credentials_included':False,'seconds':time.monotonic()-start})
 write('completion.json',completion)
 print('COMPLETE',len(members),digest,flush=True)
if __name__=='__main__':main()
