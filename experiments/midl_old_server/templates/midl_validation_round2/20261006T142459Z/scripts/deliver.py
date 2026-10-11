from analysis_core import *
import shutil

def read_if(path,default=None):return read(path) if Path(path).exists() else default

def main():
 out=R/'outputs'
 repair=R/'evidence/statistical_population_repair.json'
 if repair.exists() and (out/'S_completion.json').exists() and (out/'pairs14_completion.json').exists():
  d=read(repair);d.update(status='COMPLETE_RECOMPUTED',completed_utc=utc());write(repair,d)
 jobs=read(R/'configs/c_matrix.json');stages=[];runs=[];cost=[];index=[]
 epoch_progress=[]
 for j in jobs:
  root=R/'runs'/j['name'];ver=read_if(root/'verification.json',{});test=read_if(root/'test_verification.json',{});q=read_if(R/'queue'/f"{j['name']}.json",{'status':'PENDING'});counts={}
  for stage in ['T0','T1','T2','T3']:
   f=root/'reports'/f'stage_{stage}.json'
   if f.exists():
    d=read(f);counts[stage]=d['optimizer_steps'];stages.append({'name':j['name'],'seed':j['seed'],'family':j['method'],'strength':j['strength'],'physical_gpu':j['physical_gpu'],'gpu_uuid':j['gpu_uuid'],'stage':stage,'updates':d['optimizer_steps'],'new_formal_updates':0 if stage=='T0' else d['optimizer_steps'],'model_hash':d.get('canonical_model_state_sha256'),'report_sha256':sha(f)})
   for kind,folder in [('checkpoint','checkpoints'),('prediction','predictions')]:
    patterns=([f'canonical_{stage}.pt',f'complete_{stage}.pt'] if kind=='checkpoint' else [f'dev_{stage}.parquet',f'test_{stage}.parquet'])
    for name in patterns:
     p=root/folder/name
     if p.exists():index.append({'run':j['name'],'seed':j['seed'],'stage':stage,'kind':kind,'path':str(p),'bytes':p.stat().st_size,'sha256':sha(p) if kind=='prediction' else None,'model_tensor_sha256':d.get('canonical_model_state_sha256') if f.exists() else None,'fingerprint_type':'prediction file SHA' if kind=='prediction' else 'stage report normalized model hash; complete state hashes in checkpoint'})
  new=sum(v for k,v in counts.items() if k!='T0');runs.append({**j,'stage_saved_updates':counts,'new_saved_formal_updates':new,'train_verified':bool(ver),'test_verified':bool(test),'queue_status':q['status']})
  for phase,f in [('inference',root/'test_cost.json')]:
   for item in read_if(f,[]):cost.append({'name':j['name'],'seed':j['seed'],'gpu_uuid':j['gpu_uuid'],'phase':phase,'reuse':'new',**item})
  stats=read_if(root/'status.json',{});cost.append({'name':j['name'],'seed':j['seed'],'gpu_uuid':j['gpu_uuid'],'phase':'training_plus_consolidation_dev_and_checkpoint_IO','reuse':'new','seconds':stats.get('wall_seconds'),'not_pure_algorithm_speed':True})
  logfile=R/'logs'/f"{j['name']}_train.log"
  if logfile.exists():
   epochs=[]
   for line in logfile.read_text().splitlines():
    if 'run progress: ' in line:
     try:d=json.loads(line.split('run progress: ',1)[1])
     except json.JSONDecodeError:continue
     if d.get('event_type')=='epoch_complete':epochs.append(d)
   cost.append({'name':j['name'],'seed':j['seed'],'gpu_uuid':j['gpu_uuid'],'phase':'training_epochs_including_epoch_checkpoint_IO','reuse':'new','seconds':sum(d.get('wall_seconds',0) for d in epochs),'observed_epoch_events':len(epochs),'new_observed_updates':sum(604 for d in epochs if d.get('stage')!='T0')})
  saved_epochs={}
  for d in (epochs if logfile.exists() else []):
   if d.get('stage')!='T0':saved_epochs[d['stage']]=max(saved_epochs.get(d['stage'],0),d['global_step'])
  for st,n in counts.items():
   if st!='T0':saved_epochs[st]=max(saved_epochs.get(st,0),n)
  epoch_progress.append({'run':j['name'],'seed':j['seed'],'GPU':j['physical_gpu'],'saved_epoch_updates_including_partial_stages':sum(saved_epochs.values()),'by_stage':saved_epochs})
  ev=root/'diagnostics/events.jsonl'
  if ev.exists():
   for line in ev.read_text().splitlines():
    try:d=json.loads(line)
    except json.JSONDecodeError:continue
    if d.get('event')=='consolidation':cost.append({'name':j['name'],'seed':j['seed'],'gpu_uuid':j['gpu_uuid'],'phase':'consolidation_importance_estimation','reuse':'new','stage':d.get('stage'),'seconds':d.get('importance_seconds'),'estimator_unchanged':d.get('estimator_unchanged')})
  diag=root/'diagnostics'
  if diag.exists():
   for f in diag.glob('*.json'):
    d=read(f)
    if 'consolidation' in f.name or 'cost' in f.name or 'importance' in f.name:write(R/'evidence'/f"cost_{j['name']}_{f.name}",d)
 cost.extend([{'name':'M internal baseline','phase':'training_inference','reuse':'reused','sequences_or_settings':'69 rows /23 settings','new_updates':0},{'name':'V seed2027 extremes','phase':'training_inference','reuse':'reused','sequences_or_settings':6,'new_updates':0},{'name':'V CheXpert validation','phase':'inference','reuse':'reused','sequences_or_settings':'111 stage slots','new_updates':0}])
 for f in (R/'evidence').glob('*_acceptance.json'):
  d=read(f);cost.append({'name':f.stem,'phase':'technical_acceptance','reuse':'new','seconds':d.get('wall_seconds'),'technical_updates':d.get('technical_updates'),'formal_updates':0,'gpu_uuid':d.get('gpu_uuid')})
 for f in (R/'queue').glob('analysis_*.json'):
  d=read(f)
  if 'script' in d:cost.append({'name':d['script'],'phase':'CPU_statistics','reuse':'new','seconds':d.get('seconds'),'status':d['status'],'threads':1})
 write(out/'T_execution_records.json',runs);pd.DataFrame(stages).to_csv(out/'T_stage_completion.csv',index=False);pd.DataFrame(cost).to_csv(out/'cost.csv',index=False);pd.DataFrame(index).to_csv(R/'SERVER_ASSET_INDEX.csv',index=False)
 required14=['pool14_completion.json','pairs14_completion.json','clinical14_completion.json','G1_pool14_completion.json'];required20=['pool20_completion.json','pairs20_completion.json','clinical20_completion.json','G1_pool20_completion.json'];have=lambda names:all((out/n).exists() and read(out/n).get('status','').startswith('COMPLETE') for n in names)
 alltrain=all(x['train_verified'] for x in runs);alltest=all(x['test_verified'] for x in runs);total=sum(x['new_saved_formal_updates'] for x in runs)
 write(out/'T_epoch_checkpoint_progress.json',{'utc':utc(),'runs':epoch_progress,'definition':'native epoch_complete occurs after resume checkpoint saved; excludes unsaved current steps'})
 T={'saved_epoch_updates_including_partial_stages':sum(x['saved_epoch_updates_including_partial_stages'] for x in epoch_progress),'status':'COMPLETE' if alltrain and alltest and total==217440 else ('PARTIAL_TECHNICAL_BLOCK' if any(x['queue_status']=='FAILED' for x in runs) else 'IN_PROGRESS'),'verified_training_sequences':sum(x['train_verified'] for x in runs),'verified_test_sequences':sum(x['test_verified'] for x in runs),'saved_formal_updates':total,'planned_updates':217440,'new_T0_updates':0}
 A={'status':'COMPLETE' if have(required14+required20) and read_if(out/'final_state_verification.json',{}).get('status')=='PASS' and read_if(R/'queue/analysis_clinical_metrics_20.json',{}).get('status')=='COMPLETE' else 'PARTIAL_BASE14_COMPLETE' if have(required14) else 'IN_PROGRESS_OR_TECHNICAL_BLOCK','original14_complete':have(required14),'expanded20_complete':have(required20),'final_state_verification':read_if(out/'final_state_verification.json',{}).get('status','NOT_YET_DUE'),'candidate_counts_per_seed':[14,20]};write(out/'A2_completion.json',A)
 B=read_if(out/'B2_completion.json',{'status':'PENDING'});S=read_if(out/'S_completion.json',{'status':'PENDING'});complete=T['status']==A['status']==S['status']=='COMPLETE' and B.get('validation_paired_comparisons')==6
 failures={p.stem:read(p) for p in (R/'queue').glob('analysis_*.json') if read(p).get('status')=='FAILED'}
 completion={'utc':utc(),'overall':'COMPLETE_EXECUTABLE_SCOPE_TEST_WAITING_ASSET' if complete and not failures else 'IN_PROGRESS_OR_PARTIAL','T':T,'A2':A,'B2':B,'S':S,'analysis_failures':failures,'test_independent_status':B.get('test_status','PENDING'),'package_verified':'see package_validation.json, independently generated after this file','historical_tests_visible':True};write(R/'completion.json',completion)
 # Preserve final baseline and previous evidence without exporting private raw records.
 for f in ['RUN_SUMMARY.csv','SEED_SUMMARY.csv','STAGE_SUMMARY.csv','DEV_MODEL_STAGE_SUMMARY.csv','paired_patient_bootstrap.csv']:
  p=M/'derived'/f
  if p.exists():shutil.copyfile(p,out/('M_reused_'+f))
 for f in ['A_paired_bootstrap.csv','B_validation_metrics.csv','B_validation_retention.csv','B_validation_operating_points.csv','B_unintroduced_NA.csv','C_three_point_summary.csv']:
  p=V/'outputs'/f
  if p.exists():shutil.copyfile(p,out/('V_reused_'+f))
 text=['# MIDL 第二轮：多 seed 保持与选择证据',f'\n更新：{utc()}。本轮目录：`{R}`。',f'\n当前状态 **{completion["overall"]}**。训练验收 {T["verified_training_sequences"]}/12，test验收 {T["verified_test_sequences"]}/12，已完成阶段的正式更新 {total:,}/217,440，计入未完阶段的epoch checkpoint则已保存 {T['saved_epoch_updates_including_partial_stages']:,} 更新；新增T0为0。过程状态不等于最终完成。', '\n## 研究问题与正式采用', '\n本轮检验固定候选池中，开发集平均能力选择与四个已学疾病×来源单元的保持约束会选出什么模型，并在固定test上量化能力代价与保持变化。M最终69行／23设置、V六条2027强度直接采用；25个取消项继续排除。EWC2027固定采用GPU1修正版。历史Joint及跨卡例外保留，不宣称全部硬件匹配。', '\nM的旧顶层计数、V的旧WAITING及缺失的reference_adoption_map文件定位差异见evidence/adoption_inconsistencies.json；本轮实际采用映射独立保存在reference_adoption_map.json。', '\n点估计保留image/volume权重。Fws为CM(T0)/PE(T2)×CXR/CT四个有符号AUROC损失的最大值，Fmean为相同四单元均值；AP-F另用14旧类及历史最佳阶段。患者仅作为成对簇。', '\n## 原14池与扩展20池选择']
 for pool in [14,20]:
  f=out/f'pool{pool}_selection_results.csv'
  if not f.exists():text.append(f'\n{pool}池尚未完成，不使用不完整候选池替代。');continue
  df=pd.read_csv(f);q=df[(df.criterion.isin(['max_mAP','constrained']))&(df.epsilon==.02)];text.append(f'\n{pool}池每seed独立选择；Joint不参与。主ε=2pp，敏感性1/3/5pp独立保存。')
  text.append('\n|seed|准则|选择|test mAP %|test Fws pp|\n|---|---|---|---:|---:|')
  for row in q.itertuples():text.append(f'|{row.seed}|{row.criterion}|{row.key if row.status=="SELECTED" else row.status}|{row.test_mAP*100:.3f}|{row.test_Fws*100:.3f}|')
  for criterion,g in q.groupby('criterion'):
   text.append(f'\n{criterion}：test mAP均值±样本SD {g.test_mAP.mean()*100:.3f}±{g.test_mAP.std(ddof=1)*100:.3f}%；test Fws {g.test_Fws.mean()*100:.3f}±{g.test_Fws.std(ddof=1)*100:.3f}pp；Fws>5pp {int((g.test_Fws>.05).sum())}/3，未选出/不定项 {int((g.status!="SELECTED").sum())}/3。')
  constrained=q[q.criterion=='constrained'];text.append(f'\n约束选择相对无约束选择的test mAP绝对代价均值 {constrained.test_mAP_cost_vs_unconstrained.mean()*100:.3f}pp。选择次数不是精确部署失败概率；dev的2pp与test审计5pp不是同一个门槛。')
 text.extend(['\n部分辅助平均准则本就选择SI，详见逐seed选择表，不能表述为所有平均指标都会漏掉保持损失。新分析平局规则为主目标、较小Fws、稳定config ID（容差1e−12）；C gate继续独立使用reference→low→high。NO_FEASIBLE与INDETERMINATE单列。','\n## 强度比较与技术证据','\nseed2028固定物理GPU0 RTX4000 Ada；seed2029固定物理GPU1 RTX PRO4500 Blackwell。真实同seed同家族完整T0载入已验证。每家族×seed先用独立技术轨迹验收，再从原T0正式启动；LwF合法空T0 teacher随后由前一canonical重建。各家族全部三强度×三seed dev封存后才进入其新增test；历史test可见，不称未见test或事前注册。'])
 for fam in ['ewc','si','lwf']:
  gate=read_if(out/f'gate_{fam}.json')
  if gate:
   for d in gate['seeds']:text.append(f'\n{fam} seed{d["seed"]}：{d["status"]}；开发Fws分歧 {d.get("signal_difference",float("nan"))*100:.3f}pp。')
  else:text.append(f'\n{fam}三seed gate待该家族dev完成；原2027结果仍是'+{'ewc':'FAIL 0pp','si':'PASS 5.111pp','lwf':'PASS 4.084pp'}[fam]+'。')
 text.append('\ngate仅是固定三点网格内两种开发选择的分歧，不是显著性、非劣效或训练验收；无论PASS/FAIL都保留并评价全部强度。MAS及三家族独立三点池见family_pool_selections.csv。')
 text.append('\n## 配对区间、外部支持与固定工作点')
 for f,label in [(out/('pool20_paired_CI.csv' if (out/'pool20_paired_CI.csv').exists() else 'pool14_paired_CI.csv'),'内部'),(out/'B2_MAS_paired_CI.csv','CheXpert validation')]:
  if f.exists():
   df=pd.read_csv(f)
   if 'scope' in df:df=df[(df.scope=='MAS_primary')&(df.metric=='CM_CXR_delta')].rename(columns={'a':'key'})
   text.append(f'\n{label}：低MAS强度−λ1的CM CXR保持ΔAUROC差，10,000次患者簇配对，95%百分位区间（pp）：')
   for q in df.itertuples():text.append(f'\n- {q.key} seed{q.seed}：{q.estimate*100:.3f} [{q.CI95_low*100:.3f}, {q.CI95_high*100:.3f}]，有效{q.valid_repeats}/10000。')
 text.extend(['\n这些test区间条件于dev已选模型和固定阈值，不包含选择过程的不确定性。赢家直接pair单独计算，未用候选相对中间参照的CI代替。两来源患者簇独立抽样，同来源所有模型/阶段共用权重，Fws每次重算。V旧1000次保持区间及M六行终点区间分别保留，不合并。',f'\n外部独立test状态：**{B.get("test_status","PENDING")}**。定向根目录核查见B2_asset_audit.json；医生标签500行已核SHA，影像缺失时不推理、不申请凭证。需要与官方Study键对应、带AP/PA元数据的独立test影像。恢复核查：`bash {R}/COMMANDS.sh external-check`。原111槽计划保留，未知标签排除，未引入类NA；Consolidation没有后续保持窗口。项目五共享类包含Lung Opacity，不冒称官方竞赛五类。RAD未执行。','\nvalidation六个低强度−MAS1保持差点估计均为负；五个95%区间跨零，只有MAS.25 seed2028区间完全低于零，不能统称外部复现成功。validation只有CXR，区间解释限于200 study/200患者、202正位图；CM实际66阳性/134阴性支持见B2_MAS_paired_CI.csv。根据实际差值和CI评价支持程度，不预设外部复现成功。', '\n工作点继承首次合法内部dev的90%敏感度/Youden阈值。负翻转仅主选择赢家、MAS三点和SI参考的四单元；输出阳性image/volume旧×新检出四格，分别给丢失/全部阳性及丢失/旧真阳性，分母0为NA，并验证敏感度变化恒等式。Joint追加仅限T0六类，采用正式FT共同T0及其阈值，PE不生成T0保持；Joint为全量重训参照。','\n## 审核预算、G1与解释限制'])
 if S.get('status')=='COMPLETE':text.append(f'\nS已完成{S["candidate_evaluations"]:,}次候选评价。各来源按患者无放回抽样，10/25/50/75%各500次，100%仅一次。经验分位带、完整支持、无效比例及选择频率分别保存；不是总体CI或临床功效，不把重复或seed当新增患者。')
 else:text.append('\nS经验预算分析尚在执行，完成前不声称已有稳定性结论。')
 if (out/'S_selection_stability.csv').exists():
  ss=pd.read_csv(out/'S_selection_stability.csv')
  for fraction in [.1,.75]:
   for criterion in ['max_mAP','constrained']:
    values=ss[(ss.fraction==fraction)&(ss.criterion==criterion)].sort_values('seed');rates='/'.join(f'{v*100:.1f}%' for v in values.same_as_full_frequency);text.append(f'\n{fraction*100:.0f}%完整来源dev患者子集上，{criterion}与全样本相同的频率为{rates}（seed2027/2028/2029）。这是当前病例池内决策稳定性，不是临床功效。')
  empirical=pd.read_csv(out/'S_test_empirical_distribution.csv')
  for fraction in [.1,.25]:
   values=empirical[empirical.fraction==fraction].sort_values('seed');rates='/'.join(f'{v*100:.1f}%' for v in values.negative_sign_frequency);text.append(f'\nMAS.25−MAS1 CM CXR保持差在{fraction*100:.0f}%完整test患者子集上的负号频率为{rates}。经验分位带见S_test_empirical_distribution.csv，不是总体CI或检出功效。')
  text.append('\n统计口径复核修正：患者总体使用完整来源病例池，含所有目标标签均未知的患者，评价时仍按原mask排除未知标签。初版由可评价单元构建患者总体的结果已封存为superseded；修正仅重算内部区间和S，未改点估计、正式选择或训练，见evidence/statistical_population_repair.json。')
 for pool in [14,20]:
  g=read_if(out/f'G1_pool{pool}_completion.json')
  if g:text.append(f'\nG1/{pool}池：{g["status"]}；独立dev记录{g.get("unique_dev_records","NA")}，跨阶段引用{g.get("stage_references","NA")}，改变选择{g.get("changed_selections","NA")}。仅删除已证实内容组的dev预测引用；不清洗数据、不改历史gate/阈值、不重训，不能去掉已进入训练的影响或证明全库无重复。')
 text.extend(['\n## 图表、成本和交付','\noutputs/figures提供PDF/SVG/PNG及scripts/figures.py。mAP来源/疾病贡献账本与四单元Fmean→Fws分别呈现，不称混合口径的可加机制分解。训练/巩固/推理/统计成本及复用与新增分开记录，跨GPU墙钟不作纯算法速度比较。训练总墙钟若含dev及I/O明确标注，未知细分不制造数字。',f'\n只读状态：`bash {R}/COMMANDS.sh status`。队列及分析进程脱离会话运行；原调度器不重启、原锁inode不替换。失败只隔离有关项，见queue和logs；同冻结实验可恢复，不替换seed。','\n轻量包仅匿名聚合、必要代码/配置和资产路径/指纹索引；原ID、影像、原CSV、逐患者预测与checkpoint留服务器。包成员字节数/SHA及实际解包复核见package_manifest.json、package_validation.json；外部包SHA另存。','\n本轮不写论文全文，不处理官方LLM政策，不增加方法、强度、seed、T0或协议。'])
 if failures:text.append('\n待修复分析项：'+', '.join(failures))
 (R/'REPORT.md').write_text('\n'.join(text)+'\n')
 print(completion['overall'],T,A,flush=True)
if __name__=='__main__':main()
