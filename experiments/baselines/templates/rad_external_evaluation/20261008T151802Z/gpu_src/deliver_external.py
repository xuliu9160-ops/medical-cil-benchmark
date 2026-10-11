from gcommon import *
import numpy as np,tarfile,tempfile,shutil,time

def plots():
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 out=R/'outputs/external/figures';out.mkdir(exist_ok=True)
 rows=read(R/'outputs/external/retention.json');fig,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,d in zip(axes,['Cardiomegaly','Pleural Effusion']):
  for k,label in [('mas','MAS 1'),('mas_lambda_0p5','MAS .5'),('mas_lambda_0p25','MAS .25')]:
   rr=sorted([r for r in rows if r['source']=='RAD_CT' and r['key']==k and r['disease']==d],key=lambda r:r['seed']);ax.plot([r['seed'] for r in rr],[100*r['delta_AUROC'] for r in rr],'o-',label=label)
  ax.axhline(0,color='gray',ls='--');ax.set_title(d+' | RAD CT');ax.set_xticks([2027,2028,2029]);ax.set_ylabel('Final minus first AUROC (pp)');ax.legend(fontsize=8)
 fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(out/('01_external_retention.'+ext),dpi=180)
 plt.close(fig)
 work=read(R/'outputs/external/operating_points.json');fig,axes=plt.subplots(1,2,figsize=(12,4))
 for ax,d in zip(axes,['Cardiomegaly','Pleural Effusion']):
  rr=[r for r in work if r['point']=='sensitivity90' and r['disease']==d and r['key'] in ['mas','mas_lambda_0p25']];x=np.arange(len(rr));ax.bar(x,[-100*r['lost_over_all_positive'] for r in rr],label='Lost / all positives');ax.bar(x,[100*r['gained_over_all_positive'] for r in rr],label='Gained / all positives');ax.set_xticks(x,[r['key'].replace('mas_lambda_0p25','MAS .25').replace('mas','MAS 1')+'\n'+str(r['seed']) for r in rr],fontsize=7);ax.set_title(d+' | fixed internal sensitivity90 threshold');ax.set_ylabel('Share of all external positives (%)');ax.legend(fontsize=7)
 fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(out/('02_operating_point_consequences.'+ext),dpi=180)
 plt.close(fig)
 rows=read(R/'outputs/external/selection_consequences.json');fig,axes=plt.subplots(1,2,figsize=(11,4))
 for ax,metric,title in zip(axes,['CT_retention_gain','Fws_ext_gain'],['RAD CT retention gain','Four-cell external retention gain']):
  for pool,mark in [(14,'o'),(20,'s')]:
   rr=[r for r in rows if r['pool']==pool];ax.scatter([100*r['CT_fixed5_AP_cost'] for r in rr],[100*r[metric] for r in rr],marker=mark,label=f'Pool {pool}')
   for r in rr:ax.annotate(str(r['seed']),(100*r['CT_fixed5_AP_cost'],100*r[metric]),fontsize=8)
  ax.axhline(0,color='gray',ls='--');ax.axvline(0,color='gray',ls='--');ax.set_xlabel('Max-mAP minus constrained: final CT fixed-5 AP (pp)');ax.set_ylabel(title+' (pp)');ax.legend()
 fig.tight_layout()
 for ext in ['png','pdf','svg']:fig.savefig(out/('03_selection_transfer.'+ext),dpi=180)
 plt.close(fig)

def main():
 acceptance=read(R/'evidence/gpu/statistics_acceptance.json');assert acceptance['status']=='PASS';assert read(R/'evidence/gpu/inference_completion.json')['status']=='COMPLETE'
 plots();primary=[r for r in read(R/'outputs/external/paired_MAS_contrasts.json') if r['role']=='primary'];choices=read(R/'outputs/external/selection_consequences.json');ready=read(R/'DATA_READINESS.json');start=read(R/'queue/gpu/launch.json')['utc']
 lines=['# RAD固定模型外部评价报告','',f'目录：`{R}`。本轮已完成63逻辑槽、51唯一状态的RAD外部CT推理和冻结统计；训练updates=0。启动时间：{start}；交付时间：{utc()}。','','实测：3630次检查、3072名患者全部纳入。官方train/valid/test为2286/984/360，均作为当前项目外部数据，不称整个发布子集为官方test。MD5、CRC、全量解码和缓存通过，无重复内容、标签冲突或排除。保留180项body bbox提示、100项方向筛查提示和1项空气峰提示，未据此调整方向、阈值或病例集。','','外部保持：主要差值为CM的Δ(MAS .25)−Δ(MAS 1)，Δ=最终AUROC−首次合法阶段AUROC，正值表示弱MAS相对保持更好。','', '| seed | CM保持差 (pp) | 患者簇95% CI (pp) |','|---|---:|---:|']
 for q in primary:lines.append(f"| {q['seed']} | {100*q['estimate']:.3f} | [{100*q['CI']['lower']:.3f}, {100*q['CI']['upper']:.3f}] |")
 values=[q['estimate'] for q in primary];lines+=['',f'三seed主要差均值为{100*np.mean(values):.3f} pp，样本SD为{100*np.std(values,ddof=1):.3f} pp。各seed正负方向按实测展示，不要求CT复现胸片退化。完整初学/最终绝对能力及有符号变化见retention、stage_metrics表。Joint仅提供最终能力参照。','','工作点后果：CM锚T0、PE锚T2；60个内部CT dev volume工作点原样应用。operating_points列出敏感度、特异度、阳性四格、丢失/全部阳性及丢失/旧真阳性。已逐项验证敏感度变化=新增/全部阳性−丢失/全部阳性。内部90%目标不代表RAD能达到90%。','','选择迁移：最大mAP赢家最终AP−约束赢家最终AP为能力代价；赢家最差损失之差为约束规则的保持收益。下表单位均为pp。','', '| pool | seed | CT固定5类AP代价 | CT保持收益 | 外部四格Fws收益 |','|---|---|---:|---:|---:|']
 for q in choices:lines.append(f"| {q['pool']} | {q['seed']} | {100*q['CT_fixed5_AP_cost']:.3f} | {100*q['CT_retention_gain']:.3f} | {100*q['Fws_ext_gain']:.3f} |")
 lines+=['','两池赢家来自V2原封存规则，RAD未用于再选模。每seed配对区间及三seed均值±样本SD分别列出。固定5类AP包含有说明的肺部opacity操作性映射，不称原18类mAP；CM/PE逐病种代价另列，未将两来源能力简单平均。','','双来源：复用E/X已完成CheXpert独立test的500名患者/500个study预测并核对模型身份；不重跑胸片。四格为CM/PE×CXR/CT。Fws_ext取四格有符号损失最大值，Fmean_ext取均值，不截断负值。两来源独立抽患者簇，来源内各模型/阶段配对，每次重算Delta、max/mean及规则差。缺格时应记NA；本批实际资格见表。','','解释与边界：这是两机构、不同患者群与不同标签机制组成的描述性外部评价，不是同患者双模态试验、模态纯因果效应或临床非劣效证明。RAD标签为SARLE报告抽取；0表示未抽取，不是医生逐体积确认阴性。发布数组已截断[-1000,1000]并插值到0.8mm，域差异无法逆转。下游统一IPL→SAR三轴翻转、原body bbox、112³ resize、int16及原FP32入口，不另加窗口或归一化。','','方案在CheXpert结果可见后冻结，已有RAD元数据访问记录保留，不声称从未访问外部数据。统计的患者簇CI条件于已训练模型；三seed重复不增加患者数，样本SD与患者CI反映不同不确定性。主要比较/规则差10000次，描述性区间1000次；有效与退化次数逐项报告。','','图表用途：01展示外部保持方向；02展示旧工作点上的新增与丢失检出；03展示内部选择迁移的能力代价与保持收益。图表覆盖预定模型，不按结果删改。','',f"计算成本：正式RAD volume前向{acceptance['volume_forwards']}、batch前向{acceptance['batch_forward_calls']}；尾批6。CPU参考16例前向、两GPU技术验收共64例前向另计，均无训练。统计CPU秒={acceptance['CPU_seconds']:.1f}，墙钟秒={acceptance['wall_seconds']:.1f}；不按GPU数量宣称加速比。",'','交付验证：预测输入/模型/代码缓存身份已核，患者配对、独立AUROC差复算、负翻转恒等式、四格max/mean和规则差重聚合均通过。私有影像、映射、标签与逐例预测保留private；轻量包只含匿名汇总、匿名聚合bootstrap量、代码与来源hash，不含权重或凭据。历史CT-RATE同内容异标签与MIMIC缺图排除保持原样。']
 (R/'REPORT.md').write_text('\n'.join(lines)+'\n')
 complete={'status':'COMPLETE','utc':utc(),'scope':'RAD_FIXED_MODEL_EXTERNAL_EVALUATION','CPU':'COMPLETE','GPU_acceptance':'PASS','RAD_inference':'COMPLETE','CT_statistics':'COMPLETE','two_source_statistics':'COMPLETE','full_evaluation':'COMPLETE','logical_slots':63,'unique_states':51,'RAD_scans':3630,'RAD_patients':3072,'training_updates':0,'CXR_forward_calls':0,'formal_RAD_volume_forwards':acceptance['volume_forwards'],'formal_RAD_batch_forwards':acceptance['batch_forward_calls'],'GPU_released':True,'statistics_acceptance_sha256':sha(R/'evidence/gpu/statistics_acceptance.json')}
 write('completion.json',complete)
 public=['REPORT.md','DATA_READINESS.md','DATA_READINESS.json','completion.json','label_mapping.frozen.json','preprocessing.frozen.json','selection_mapping.frozen.json','statistics_plan.frozen.json','model_aliases.frozen.json','gpu_plan.frozen.json','gpu_authorization.json','outputs/model_matrix.csv','outputs/internal_CT_thresholds.frozen.csv','outputs/label_support.frozen.csv','evidence/gpu/statistics_acceptance.json','evidence/gpu/statistics_synthetic_acceptance.json','evidence/gpu/inference_completion.json','evidence/gpu/bootstrap_identity.json','evidence/gpu/CXR_reuse_acceptance.json','evidence/gpu/CPU_reference.json','evidence/gpu/GPU0_acceptance.json','evidence/gpu/GPU1_acceptance.json','evidence/gpu/cross_GPU_acceptance.json']
 public += [str(p.relative_to(R)) for p in (R/'outputs/external').rglob('*') if p.is_file()]
 public += [str(p.relative_to(R)) for p in (R/'gpu_src').glob('*.py')]
 public += [str(p.relative_to(R)) for p in (R/'src').glob('*.py')]
 # Do not export the sample-bearing technical plan, raw record, private prediction manifests or exact patient maps.
 manifest={n:sha(R/n) for n in public};write('external_package_manifest.json',manifest);package=R/'rad_external_evaluation_light.tar.gz'
 with tarfile.open(package,'w:gz') as tar:
  for n in public+['external_package_manifest.json']:tar.add(R/n,arcname=n,recursive=False)
 (R/'rad_external_evaluation_light.tar.gz.sha256').write_text(sha(package)+'  '+package.name+'\n')
 with tempfile.TemporaryDirectory(dir=R/'private') as d:
  root=pathlib.Path(d)
  with tarfile.open(package) as tar:
   for m in tar.getmembers():assert m.isfile() and not m.issym() and not m.islnk() and not pathlib.PurePosixPath(m.name).is_absolute() and '..' not in pathlib.PurePosixPath(m.name).parts
   tar.extractall(root,filter='data')
  man=read(root/'external_package_manifest.json');assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}==set(man)|{'external_package_manifest.json'}
  for n,h in man.items():assert sha(root/n)==h
  # Independently reaggregate cells and bootstrap endpoints from extracted package.
  fs=read(root/'outputs/external/four_cell_external.json');draw=np.load(root/'outputs/external/four_cell_bootstrap_losses.npz',allow_pickle=False)
  for row in fs:
   cells=[row[k+'_signed_loss'] for k in ['CM_CXR','PE_CXR','CM_CT','PE_CT']];assert abs(max(cells)-row['Fws_ext'])<1e-14 and abs(sum(cells)/4-row['Fmean_ext'])<1e-14
   arr=draw[row['key']+'_'+str(row['seed'])];q=np.quantile(np.max(arr[:,:1000],axis=0),[.025,.975]);assert np.allclose(q,[row['Fws_CI']['lower'],row['Fws_CI']['upper']],atol=1e-14,rtol=0)
  for row in read(root/'outputs/external/operating_points.json'):assert abs(row['sensitivity_change']-(row['old_0_new_1']-row['old_1_new_0'])/row['positive'])<1e-14
 write('external_package_validation.json',{'status':'PASS','utc':utc(),'safe_extract':True,'no_links_or_traversal':True,'full_manifest_hash_verification':True,'payload_files':len(public),'independent_four_cell_and_bootstrap_reaggregation':len(fs),'negative_flip_identity':'PASS','archive_sha256':sha(package),'manifest_self_coverage':'external archive SHA256; payload manifest excludes itself'})
 print('DELIVERY_COMPLETE',flush=True)
if __name__=='__main__':main()
