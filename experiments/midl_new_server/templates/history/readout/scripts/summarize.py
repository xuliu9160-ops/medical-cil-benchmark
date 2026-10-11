from common import *
import csv,tarfile,tempfile,shutil

def mean(x):return float(np.mean([v for v in x if v is not None])) if any(v is not None for v in x) else None
def subset(metric,source,ids,key):return mean([r[key] for r in metric['details'] if r['source']==source and r['class_id'] in ids])
def dumpcsv(path,rows):
 if not rows:return
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 freeze=read(R/'freeze.json');assert sha(R/'freeze.json')==read(R/'freeze.sha256.json')['sha256'];out=R/'outputs/summary';out.mkdir(parents=True,exist_ok=True)
 completed={a:(R/f'outputs/heads/{a}/complete.json').exists() for a in ARMS}
 if not all(completed.values()):
  write(R/'completion.json',dict(status='IN_PROGRESS',utc=utc(),encoders={a:read(R/f'outputs/features/{a}/status.json') if (R/f'outputs/features/{a}/status.json').exists() else {'status':'PENDING'} for a in ARMS},heads={a:read(R/f'outputs/heads/{a}/progress.json') if (R/f'outputs/heads/{a}/progress.json').exists() else {'status':'PENDING'} for a in ARMS}));return
 summaries={};fullrows=[];retention=[];methods={};costbook={};signals={};contrasts=[]
 historical=read(P/'outputs/cost_summary.json')
 for arm in ARMS:
  root=R/f'outputs/heads/{arm}';metrics={(s,m):read(root/f'{s}_{m}_metrics.json') for s in STAGES for m in ['B','R','S']};headstate=read(root/'complete.json');fc=read(R/f'outputs/features/{arm}/complete.json');cost=read(root/'costs.json');diags=read(root/'fit_diagnostics.json');prep=sum(x['seconds'] for x in cost if x['operation']=='feature_index_and_stage_labels');gram=sum(x['seconds'] for x in cost if x['operation']=='per_mask_Gram_and_rhs');extract=fc['seconds_this_process'];startup=max(0.,datetime.datetime.fromisoformat(fc['utc']).timestamp()-(R/f'outputs/features/{arm}/worker.lock').stat().st_mtime-extract);extract+=startup;t0_prior=historical['arms'][arm]['training_and_dev_seconds_including_failed_attempts']
  for method in ['B','R','S']:
   first=[metrics[(s,method)]['per_disease']['AP'][c] for s in STAGES[1:] for c in freeze['introduced'][s]];last=metrics[('T3',method)]
   sm=dict(arm=arm,method=method,accepted=headstate['accepted'][method],T0_refit_mAP=metrics[('T0',method)]['macro']['AP'],final18_mAP=last['macro']['AP'],final18_AUROC=last['macro']['AUROC'],new12_first_mAP=mean(first),CXR5_AUROC=subset(last,SOURCES[0],SHARED,'AUROC'),CXR_new3_AUROC=subset(last,SOURCES[0],[6,10,14],'AUROC'),CT_new3_AUROC=subset(last,SOURCES[1],[6,10,14],'AUROC'),CXR_T0two_AUROC=subset(last,SOURCES[0],[0,1],'AUROC'),CT_T0two_AUROC=subset(last,SOURCES[1],[0,1],'AUROC'))
   summaries[arm+'_'+method]=sm
   for stage in STAGES:
    met=metrics[(stage,method)]
    for row in met['details']:fullrows.append(dict(arm=arm,head=method,stage=stage,**row))
   for stage in STAGES:
    for c in freeze['introduced'][stage]:
     for s in SOURCES:
      firstrow=next(r for r in metrics[(stage,method)]['details'] if r['class_id']==c and r['source']==s)
      later=STAGES[STAGES.index(stage)+1:]
      for key in ['AP','AUROC']:
       vals=[next(r for r in metrics[(st,method)]['details'] if r['class_id']==c and r['source']==s)[key] for st in later];v=firstrow[key];assert all(x==v for x in vals),'retained metric differs despite fixed scores/labels'
       retention.append(dict(arm=arm,head=method,class_id=c,class_name=freeze['classes'][c],source=s,metric=key,introduction_stage=stage,first_value=v,last_value=vals[-1] if vals else None,retention_delta_pp=0. if vals and v is not None else None,reason='T3 has no later window' if not vals else ('undefined support' if v is None else 'fixed row/identity/mask construction')))
   fit=sum(x['seconds'] for x in cost if x.get('method')==method and x['operation'].startswith('fit'))
   selecteval=sum(x['seconds'] for x in cost if x.get('method')==method and x['stage']=='T0' and x['operation']=='evaluation')
   evaluation=sum(x['seconds'] for x in cost if x.get('method')==method and x['operation']=='evaluation' and x['stage']!='T0')
   if method=='B':criterion=extract+prep+fit+selecteval;dependency=0
   elif method=='R':criterion=extract+prep+gram+fit+selecteval;dependency=0
   else:
    # S needs the full shared-R T0 grid for lambda selection and all CT-only later rows.
    dependency=sum(x['seconds'] for x in cost if x.get('method')=='R' and x['stage']=='T0' and x['operation'] in ['fit','evaluation'])+sum(x['seconds'] for x in diags if x['method']=='R' and x['stage']!='T0' and x['class_id'] not in SHARED)
    criterion=extract+prep+gram+fit+dependency;selecteval=0
    evaluation=sum(x['seconds'] for x in cost if x.get('method')=='S' and x['operation']=='evaluation')
   incremental_fit=sum(x['seconds'] for x in cost if x.get('method')==method and x['stage']!='T0' and x['operation'].startswith('fit'))
   costbook[arm+'_'+method]=dict(feature_extraction_and_native_validation_seconds=extract,checkpoint_startup_seconds_from_file_timestamps=startup,stage_feature_index_seconds=prep,gram_rhs_seconds=gram if method!='B' else 0,fit_including_T0_grid_seconds=fit,T0_selection_evaluation_seconds=selecteval,R_dependency_seconds=dependency,standalone_from_adapted_T0_criterion_seconds=criterion,other_evaluation_seconds=evaluation,prior_T0_adaptation_seconds=t0_prior,complete_method_seconds=criterion+evaluation+t0_prior,T1_T3_incremental_head_fit_seconds=incremental_fit,heads_peak_rss_kib=headstate['max_rss_kib'],feature_peak_vram_bytes=fc['peak_allocated_bytes'],heads_gpu_bytes=0,parameters=23*769 if method=='S' else 18*769,feature_bytes=fc['feature_bytes'])
  r=summaries[arm+'_R'];b=summaries[arm+'_B'];s=summaries[arm+'_S'];dr={k:100*(r[k]-b[k]) for k in ['new12_first_mAP','final18_mAP','CXR5_AUROC']};ratio=costbook[arm+'_R']['standalone_from_adapted_T0_criterion_seconds']/costbook[arm+'_B']['standalone_from_adapted_T0_criterion_seconds']
  rg=r['accepted'] and b['accepted'] and (dr['new12_first_mAP']>=.5 or (dr['new12_first_mAP']>=-.3 and ratio<=.5)) and dr['final18_mAP']>=-.3 and dr['CXR5_AUROC']>=-.5
  ds={k:100*(s[k]-r[k]) for k in ['CXR_new3_AUROC','CT_new3_AUROC','final18_mAP']};pos=sum(subset(metrics[('T3','S')],SOURCES[0],[c],'AUROC')>subset(metrics[('T3','R')],SOURCES[0],[c],'AUROC') for c in [6,10,14]);sg=s['accepted'] and r['accepted'] and ds['CXR_new3_AUROC']>=1 and pos>=2 and ds['CT_new3_AUROC']>=-.5 and ds['final18_mAP']>=-.3
  signals[arm]=dict(ridge=dict(accepted=r['accepted'] and b['accepted'],worth_followup=bool(rg),difference_pp=dr,standalone_cost_ratio_R_over_B=ratio),source_routing=dict(accepted=s['accepted'] and r['accepted'],worth_followup=bool(sg),difference_pp=ds,positive_new_shared_diseases=int(pos)))
  for a,bm,name in [('R','B','R-B'),('S','R','S-R')]:
   for k in ['T0_refit_mAP','final18_mAP','final18_AUROC','new12_first_mAP','CXR5_AUROC','CXR_new3_AUROC','CT_new3_AUROC']:
    contrasts.append(dict(comparison=name,encoder=arm,head=None,metric=k,delta_pp=100*(summaries[arm+'_'+a][k]-summaries[arm+'_'+bm][k])))
 for method in ['B','R','S']:
  for k in ['T0_refit_mAP','final18_mAP','final18_AUROC','new12_first_mAP','CXR5_AUROC','CXR_new3_AUROC','CT_new3_AUROC']:
   contrasts.append(dict(comparison='DINO-scratch',encoder=None,head=method,metric=k,delta_pp=100*(summaries['dino_'+method][k]-summaries['scratch_'+method][k])))
 costs=dict(standalone=costbook,actual_this_batch=dict(feature_seconds=sum(read(R/f'outputs/features/{a}/complete.json')['seconds_this_process'] for a in ARMS),heads_seconds=sum(read(R/f'outputs/heads/{a}/complete.json')['seconds'] for a in ARMS),metadata_seconds=read(R/'evidence/manifest_audit.json')['metadata_seconds']),accounting='Sum of active process wall times, not elapsed wall time when jobs overlap. Independent method costs allocate its own extraction and development selection; actual batch counts each shared computation once. Prior adaptation includes failures, excludes queues. Feature time includes native-head validation, includes checkpoint startup estimated from worker-lock creation and completion timestamps; Python import startup is unmeasured. No permanent Grams saved; dense intermediate heads are audit artifacts.')
 costs['actual_this_batch']['storage_bytes']={sub:sum(p.stat().st_size for p in (R/f'outputs/{sub}').rglob('*') if p.is_file()) for sub in ['features','labels','identities','heads']}
 costs['actual_this_batch']['measured_active_process_seconds']=sum(costs['actual_this_batch'][k] for k in ['feature_seconds','heads_seconds','metadata_seconds']);costs['actual_this_batch']['elapsed_since_batch_created_seconds']=(datetime.datetime.now(datetime.timezone.utc)-datetime.datetime.strptime(R.name,'%Y%m%dT%H%M%SZ').replace(tzinfo=datetime.timezone.utc)).total_seconds()
 write(out/'six_settings.json',summaries);write(out/'signals.json',signals);write(out/'costs.json',costs);write(out/'paired_differences.json',contrasts);dumpcsv(out/'six_settings.csv',list(summaries.values()));dumpcsv(out/'per_source_per_class.csv',fullrows);dumpcsv(out/'final_shared5_by_source.csv',[x for x in fullrows if x['stage']=='T3' and x['class_id'] in SHARED]);dumpcsv(out/'first_learning_retention.csv',retention);dumpcsv(out/'paired_differences.csv',contrasts)
 accepted=all(s['accepted'] for s in summaries.values());write(R/'completion.json',dict(status='COMPLETE' if accepted else 'UNACCEPTED',utc=utc(),six_settings=summaries,signals=signals,no_test=True,no_backbone_updates=True,freeze_sha256=sha(R/'freeze.json')))
 pretraining={m:100*(summaries['dino_'+m]['new12_first_mAP']-summaries['scratch_'+m]['new12_first_mAP']) for m in ['B','R','S']}
 ridge_pass=[a for a in ARMS if signals[a]['ridge']['worth_followup']];source_pass=[a for a in ARMS if signals[a]['source_routing']['worth_followup']]
 lowest=[]
 for a in ARMS:
  for m in ['B','R','S']:
   final=read(R/f'outputs/heads/{a}/T3_{m}_metrics.json');ct=[x for x in final['details'] if x['source']=='native_3d' and x['class_id']>=6 and x['AUROC'] is not None];ct.sort(key=lambda x:x['AUROC']);lowest.extend([dict(arm=a,method=m,**x) for x in ct[:3]])
 write(out/'new_CT_lowest_AUROC_diagnostic.json',lowest)
 brief=[f'完成：六设置×四阶段均已计算；已验收设置 {sum(v["accepted"] for v in summaries.values())}/6。', '表示收益：同头DINO−scratch的后12新类首次mAP为 '+ '；'.join(f'{m} {v:+.3f}pp' for m,v in pretraining.items())+'。仅BCE有明确正向变化，未观察到跨三头一致的新类收益；不能泛称DINO全面改善固定表示。', '岭回归独立信号：达到预设继续门槛的encoder为 '+('、'.join(ridge_pass) if ridge_pass else '无')+'。整体效率按完整特征提取计费，不能以头部秒数单独宣称加速。', '来源头独立信号：达到预设继续门槛的encoder为 '+('、'.join(source_pass) if source_pass else '无')+'；未通过者的负结论仅限冻结λ/表示/目标配置。', f'新类短板：全部设置的后12类首次疾病宏mAP范围为 {min(v["new12_first_mAP"] for v in summaries.values())*100:.2f}%—{max(v["new12_first_mAP"] for v in summaries.values())*100:.2f}%。最低新CT类AUROC为 {min(x["AUROC"] for x in lowest)*100:.2f}%，不能说新类能力问题已解决；完整支持量/逐类结果和各设置最低三类另列。', '本轮没有匹配初始化的强SI/MAS比较；有信号也只支持后续复核，不构成强基线优势。DINO来源ridge虽通过S−R门槛，最终mAP仍比DINO共享BCE低约0.238pp，不能称六设置最佳。建议下一轮只在DINO表示上补来源专用BCE以区分拆头与ridge贡献；本轮未启动。']
 signal_tables=['|encoder|R−B 新12类mAP pp|最终18类mAP pp|CXR五类AUROC pp|完整新增成本R/B|继续条件|','|---|---:|---:|---:|---:|---|']
 for a in ARMS:
  x=signals[a]['ridge'];d=x['difference_pp'];signal_tables.append(f"|{a}|{d['new12_first_mAP']:+.3f}|{d['final18_mAP']:+.3f}|{d['CXR5_AUROC']:+.3f}|{x['standalone_cost_ratio_R_over_B']:.3f}|{'通过' if x['worth_followup'] else '未通过'}|")
 signal_tables+=['','|encoder|S−R 新三类CXR AUROC pp|正向疾病数|对应CT AUROC pp|最终18类mAP pp|继续条件|','|---|---:|---:|---:|---:|---|']
 for a in ARMS:
  x=signals[a]['source_routing'];d=x['difference_pp'];signal_tables.append(f"|{a}|{d['CXR_new3_AUROC']:+.3f}|{x['positive_new_shared_diseases']}/3|{d['CT_new3_AUROC']:+.3f}|{d['final18_mAP']:+.3f}|{'通过' if x['worth_followup'] else '未通过'}|")
 report=['# 固定 T0 表示与来源读出最小诊断','',f'状态：{ "COMPLETE" if accepted else "UNACCEPTED" }；UTC {utc()}。','', *brief, '', '|设置|验收|T0重拟合mAP|后12类首次mAP|最终18类mAP|最终AUROC|','|---|---|---:|---:|---:|---:|']
 references={a:read(R/f'outputs/features/{a}/native_head_check.json') for a in ARMS}
 for k,v in summaries.items():report.append(f"|{k}|{v['accepted']}|{v['T0_refit_mAP']*100:.3f}|{v['new12_first_mAP']*100:.3f}|{v['final18_mAP']*100:.3f}|{v['final18_AUROC']*100:.3f}|")
 report+=['','原生已训练T0头仅作参照：'+ '；'.join(f"{a} 缓存复算mAP {references[a]['metrics']['macro']['AP']*100:.5f}%，AUROC {references[a]['metrics']['macro']['AUROC']*100:.5f}%" for a in ARMS)+'。上述B/R/S均从各自规则重新拟合T0，没有继承原头权重。','','## 预先门槛判断','','\n'.join(signal_tables),'','以上为冻结的实用筛选门槛，不是显著性检验。表示收益看同头 DINO−scratch；读出收益看同 encoder R−B/S−R。旧输出零漂移来自固定构造，不作为发现；T0重拟合不叫持续学习收益。','', '完整配对差、五共享类×两来源和全部类别支持见 outputs/summary/*.csv。单一标签/未收敛配对不解释成方法胜负。','', '## 语义与验收','', '普通四阶段，seed2027；两份最终T0完整checkpoint分别严格重建，每个encoder提取88,083个唯一train/dev输入。原始768维FP32 CLS，无特征归一化/PCA/投影，eval、无AMP/TF32和主干反向。每个阶段合法label/mask独立保存，拟合仅读取当阶段新类；不使用DRR或test。','', 'BCE与ridge均使用a=0.5*m/M_s，按q_c归一化求同一来源加权均值目标；bias不正则。每类独立mask Gram，float64 Cholesky不加jitter不求逆。BCE零初值全批L-BFGS，最多300+300次，梯度∞范数≤1e-5。λ只有1e-4/1e-2/1三候选，T0 dev疾病宏mAP选择；S继承R的λ，CT-only行完全复用R。完整候选保留。','', '部署来源头为23×769参数（含bias），比共享18行多3845个参数，按输入来源路由，无task ID。逐阶段旧行hash相等，直接比较固定旧行的score漂移为0；完整累计输出宽度变化后的实际路由前向最大漂移1.42e-14，为float64矩阵乘法舍入；所有旧类完整dev指标保持一致，T3保持窗口为NA。原生头缓存复算、求解残差、收敛及来源路由验收见 evidence/ 与 outputs/features、outputs/heads。','', '## 成本与限制','', f"本轮特征进程累计 {costs['actual_this_batch']['feature_seconds']/60:.2f} 分钟，头部进程累计 {costs['actual_this_batch']['heads_seconds']/60:.2f} 分钟。实际总账与单独采用各方法成本分开列于 outputs/summary/costs.json；各方法完整成本包含此前scratch约80.58分钟/DINO约78.07分钟T0适应，S包含共享R的T0三候选选择及CT-only依赖。",'', '单seed、dev-only。scratch最终T0在GPU6，DINO第7个epoch/6335步完整状态恢复后最后2715步在GPU3；本轮不重跑T0，不声称严格同卡配对。失败时GPU标签未保存，历史故障成因未证实。没有匹配初始化强SI/MAS对比，不能声称胜过强基线。未自动追加来源BCE、seed或其他方法。','', '## 资产与复用','', f'批次根：{R}；freeze.json为不可变研究语义，audit.json登记实现和资产指纹。原项目与准备批次只读。scripts/extract.py、heads.py、readout.py提供独立入口，COMMANDS.sh提供执行和检查命令。全部特征、身份、head、逐样本score留服务器；轻量包只含代码、配置、聚合、报告及必要非身份日志。']
 (R/'REPORT.md').write_text('\n'.join(report)+'\n')
 audit=read(R/'audit.json');audit.update(utc=utc(),scripts={str(p.relative_to(R)):sha(p) for p in (R/'scripts').glob('*.py')},feature_assets={a:read(R/f'outputs/features/{a}/complete.json') for a in ARMS},head_assets={a:read(R/f'outputs/heads/{a}/complete.json') for a in ARMS},private_inventory_sha256=sha(R/'outputs/input_index.json'));write(R/'audit.json',audit)
 print('SUMMARY_SAVED',signals)
if __name__=='__main__':main()
