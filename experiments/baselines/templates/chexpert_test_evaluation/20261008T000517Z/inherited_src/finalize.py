"""Seal preparation; small metadata verification and anonymous package only."""
import ast,collections,csv,os,re,tarfile,time,hashlib,shutil,sys
from pathlib import Path,PurePosixPath
from runtime import *
from core import canonical_digest

def main():
    guard();start=time.monotonic();cpu=time.process_time()
    data=read(R/'data_readiness.json');tests=read(R/'cpu_tests.json');models=read(R/'model_asset_readiness.json');pre=read(R/'evidence/preprocessing_cpu_acceptance.json');plan=read(R/'evaluation_plan.json');views=read(R/'view_rule_validation.json')
    assert data['status']=='PASS' and tests['status']=='PASS' and tests['tests_run']==19 and tests['process_threads_observed']==1
    assert models['status']=='PASS_METADATA_ONLY' and pre['status']=='PASS' and pre['process_thread_names']==['python'] and views['status']=='PASS'
    # Content comparisons use B's existing image-hash index; validation pixels never read.
    bi=read(B/'private/B_input_index.json');test_images=read(R/'private/all_images.json');overlap=set(bi['image_hashes'])&{q['sha256'] for q in test_images}
    write('private/cross_subset_content_overlap.json',[q for q in test_images if q['sha256'] in overlap])
    identity=read(R/'evidence/subset_identity_check.json');identity.update(existing_B_validation_image_hashes=len(bi['image_hashes']),test_images_compared=len(test_images),exact_content_hash_overlap=len(overlap),content_comparison_scope='202 B frontal validation hashes only; no new validation image read; unindexed lateral images not assessed')
    write('evidence/subset_identity_check.json',identity)
    # No repeat JPEG content read; metadata only at handoff.
    changed=[q['image_id'] for q in test_images if stat(q['file'])!=q['stat_end']]
    write('private/changed_at_handoff.json',changed)
    source_changes=[];checked=[]
    for q in read(R/'private/input_fingerprints_initial.json'):
        actual=sha(q['source']);checked.append({'source':q['source'],'expected_sha256':q['sha256'],'actual_sha256':actual,'unchanged':actual==q['sha256']})
        if actual!=q['sha256']:source_changes.append(q['source'])
    write('private/input_fingerprints_final.json',checked)
    assert not changed and not source_changes and not overlap
    # One final bounded B2 check, not a queue watcher.
    old=read(R/'private/B2_initial_snapshot.json');now={}
    for rel in ['outputs/B2_completion.json','outputs/B2_asset_audit.json','queue/analysis_external_pairs.json']:
        now[rel]={'sha256':sha(B2/rel),'content':read(B2/rel),'unchanged':sha(B2/rel)==old['records'][rel]['sha256']}
    names=sorted(p.name for p in (B2/'outputs').iterdir());new_names=sorted(set(names)-set(old['output_filenames']))
    write('private/B2_handoff_snapshot.json',{'utc':utc(),'records':now,'new_output_filenames_since_start':new_names})
    overlap_b2=read(R/'evidence/B2_overlap.json');overlap_b2.update(handoff_checked_utc=utc(),test_status_at_handoff=now['outputs/B2_completion.json']['content']['test_status'],B2_external_records_unchanged=all(q['unchanged'] for q in now.values()),new_output_filenames_since_start=new_names)
    write('evidence/B2_overlap.json',overlap_b2)
    assert overlap_b2['test_status_at_handoff']=='WAITING_ASSET'
    # Static check: isolate B functions, don't execute any old job script.
    static=[]
    for p in sorted((R/'src').glob('*.py')):
        ast.parse(p.read_text());static.append({'name':p.name,'parses':True,'sha256':sha(p)})
    write('evidence/static_review.json',{'utc':utc(),'status':'PASS_SYNTAX_AND_MANUAL_ENTRY_REVIEW','files':static,'old_B_scripts_imported':False,'review':'prepare_b/infer_b/finish_b/evaluate_a have top-level data or wildcard imports; not imported. Only named original decoder/normalise and weighted rank function extracted by AST. Model loader exists only behind future owner API and is not called. CLI has no execution flags.','models_loaded':0})
    slots=read(R/'private/model_slots.json');t0=[]
    for seed in [2027,2028,2029]:
        q=[s for s in slots if s['seed']==seed and s['stage']=='T0' and s['key'] in ['mas','mas_lambda_0p5','mas_lambda_0p25']]
        t0.append({'seed':seed,'slots':[s['slot_id'] for s in q],'historical_tensor_hashes_identical':len({s['model_tensor_sha256'] for s in q})==1,'current_stats_match':all(s['stat_matches_frozen'] for s in q),'scope':'historical B actual loaded state identity plus current stat; future actual tensor verification still required'})
    write('evidence/MAS_T0_identity.json',t0)
    config=read(R/'configs/future_inference.disabled.json')
    config['source_sha256']={rel:sha(R/rel) for rel in ['src/core.py','src/evaluation.py','src/future_entry.py','src/original_preprocessing.py','src/runtime.py']}
    config['model_code_manifest_sha256']=sha(R/'evidence/frozen_model_code_manifest.json')
    config['source_sealed_utc']=utc();write('configs/future_inference.disabled.json',config)
    from future_entry import preflight
    write('evidence/disabled_entry_preflight.json',preflight(config))
    write('input_fingerprints.json',{'scope':'small input evidence copied in R/private; no large checkpoint content reads','count':len(checked),'all_unchanged':not source_changes,'private_input_index_sha256':sha(R/'private/input_fingerprints_final.json'),'gold_sha256':data['gold_sha256'],'image_label_sha256':data['image_label_sha256'],'image_manifest_sha256':data['private_image_manifest_sha256'],'image_content_list_sha256':data['content_list_fingerprint'],'threshold_sha256':models['threshold_sha256']})
    write('source_fingerprints.json',{str(p.relative_to(R)):sha(p) for parent in ['src','tests'] for p in sorted((R/parent).glob('*.py'))})
    write('config_fingerprints.json',{rel:sha(R/rel) for rel in ['evaluation_plan.json','view_policy.json','statistics_schema.json','configs/future_inference.disabled.json','COMMANDS.sh']})
    write('evidence/handoff_data_stat.json',{'utc':utc(),'images_checked':len(test_images),'changed':len(changed),'small_input_files_checked':len(checked),'changed_inputs':len(source_changes),'images_redecoded':0})
    selection=read(R/'evidence/selection_membership.json');selcounts=collections.Counter(q['preparation_membership'] for q in selection['rows']);runtime=read(R/'evidence/preprocessing_recovery.json')
    measured_cpu=data['cpu_seconds']+runtime['cpu_seconds']+models['cpu_seconds']+tests['cpu_seconds']
    measured_wall=data['wall_seconds']+runtime['wall_seconds']+models['wall_seconds']+tests['wall_seconds']
    rows='\n'.join('| '+c+' | '+str(v['positive'])+' | '+str(v['negative'])+' | '+str(v['unknown'])+' |' for c,v in data['study_support'].items())
    report=f'''# CheXpert独立test准备交付

**CPU准备完成；真实推理/评价保持关闭。** 方案冻结于 **{plan['frozen_utc']}**；交付检查于 {utc()}。目录为 `{R}`。冻结发生在I已读取test身份/标签并抽样解码之后、B/B2 validation结果已可见之后；不声称整个研究从未见外部数据，也不回溯冻结时间。本轮没有test预测或模型指标。

## 数据与正位入口

官方README版本`2a79492e9ecdf1c3cad74d968134cadc16be4a70`明确CheXpert/test发布目录、标签CSV和frontal/lateral影像ID命名；[仓库](https://github.com/rajpurkarlab/cheXlocalize)与[Stanford AIMI](https://aimi.stanford.edu/datasets/chexlocalize)说明test为668张/500患者。小型原文与抓取指纹在evidence。采用已授权的有限修订：仅严格`view[1-9][0-9]*_(frontal|lateral).jpg`发布格式，主集纳入frontal，`view_source=official_filename`、`AP_PA=NOT_PROVIDED`；侧位排除，不能做AP/PA亚组。

validation只读234行元数据和原清单：169 AP、33 PA均命名frontal；32 lateral均与元数据一致。准确重现B原202张正位，异常0、冲突0、validation影像读取/推理0。证据：view_rule_validation.json，逐行索引在private。

实际完整串行解码 **668/668 PASS**，总JPEG字节 **{data['bytes']:,}**，全部灰度L；失败0、内容/标签冲突0、首尾stat变化0。命名正位**518**、侧位**150**、未知0。最终518张正位覆盖**500 Study、500患者**：482个Study各1张，18个各2张；无可用正位Study为0。518不是患者数。完整身份/路径/内容SHA/尺寸/通道/失败原因/首尾stat及分类清单均在private；未保存影像或224缓存。自算JPEG SHA只作为当前内容身份，不冒充独立官方校验和。

官方Study CSV两副本均为500行、33,692字节，SHA `{data['gold_sha256']}`。影像CSV14列逐图核对9,352单元，0差异。关联保留完整CheXpert-v1.0/test/patient/study键，仅使用I已核发布包装前缀。0/1和布尔显式解析；−1、空值、未知mask，不转阴性。以下支持量按Study去重：

| 类别 | 阳性Study | 阴性Study | 未知Study |
|---|---:|---:|---:|
{rows}

validation/test保留完整subset命名空间；不根据数字ID推断同一患者。既有202张B正位validation内容hash与668张test比对，重叠0；未重新读validation影像，也未声称拥有跨subset真实身份crosswalk或检查了未索引侧位。

5张固定不同尺寸frontal的无模型预处理与B原`decode_radiograph_uint8`/`Radiograph2DLoader._normalise`逐元素相同，max_abs=0；L、最长边224 bilinear、中心零填充、单通道/255、mean.5/std.25。只导出shape、误差、指纹。无RGB、裁剪或新归一化。

## 模型、阈值与B2

从B原catalog逐项继承9增量配置×4阶段×3seed+3Joint，共**111逻辑槽**。111槽均有既有完成记录、当前checkpoint stat一致、B头部与实际加载历史tensor指纹一致；本轮不打开checkpoint，不据文件存在推断训练完成。私有逐槽文件保存精确路径、方法λ/config、seed、stage、首次合法类和指纹出处。无缺失/改变槽；当前实际tensor/hash复核属于未来NOT_RUN。

历史状态分为**90**个潜在物理forward组，真正复用仍须未来实际模型状态/输入/源码/head/设备等身份核验；MAS三强度各seed共同T0单独保留证据。逻辑槽与物理完整数据forward、batch调用分别记账，本轮均为0。

300项阈值SHA **{models['threshold_sha256']}** 与B冻结一致，786项合法阶段/类别/工作点绑定无缺口；内部MIMIC dev首次合法阶段Study max阈值后续阶段不变。270个Joint共用旧阈值比较引用单独列在private，与Joint自身阈值终点严格分表，不现场拟合。项目五类包含Lung Opacity，不是含Edema的官方竞赛五类。

内部dev冻结选择27条中{selcounts.get('IN_PREPARED_MATRIX',0)}条选中配置在111槽内；{selcounts.get('NO_SELECTION',0)}条保留原NO_FEASIBLE/NO_SELECTION（2028、2029的epsilon=.01约束），真正选中但矩阵外{selcounts.get('OUT_OF_PREPARED_MATRIX',0)}条。没有为填表扩矩阵或根据CheXpert重选。

B2开工与交付两次定点核查：仍为**WAITING_ASSET**，明确external完成/登记文件未变化，尚无已登记的本test接入；依据和检查范围见evidence/B2_overlap.json，私有快照含锁状态及输出文件名。该结论只针对指定登记/输出目录，非全服务器排他性证明。本准备供B2未来owner接续，不触发B2、不抢锁、不修改队列、不发送消息；未建立第二套运行推理。

## 冻结统计与已通过检查

Study逐类max；首次合法阶段为LO/CM T0、Atelectasis T1、PE T2、Consolidation T3。AP/AUROC缺阳或缺阴为NA，ECE/Brier按有效标签和B固定10分箱；未学类、缺预测、无分母均显式NA和支持量。Consolidation无后续保持窗口，不将零差写作成功。

主比较MAS .25−1的CM/CXR AUROC保持差，直接计算`(T3−tau)_.25−(T3−tau)_1`的配对CI；PE预设次要，.5及固定其他配置补充。主配对10,000次患者簇、固定seed271828、各方法/阶段/seed共用索引；描述性1,000次seed314159。95%线性分位区间，有效重采样须≥90%；逐seed再三seed均值/样本SD，患者CI不充当训练随机性CI。多比较为未调整边际区间，次要/补充不作家族错误率控制声明。

固定阈值敏感度/特异度、成对变化与阳性患者旧/新检出四格分开；多Study患者以有效阳性Study中任一检出定义患者检出，Study工作点仍独立报告。丢失/全部阳性与丢失/旧真阳性分别计算。内部经验90%阈值不保证外部90%，AUROC稳定不能推出工作点稳定。外部指标只称CXR，validation/test分报；不自动证明临床非劣效或上线安全。

**19项合成CPU测试PASS**：多图max、多Study患者簇、parser、仅单类/未学NA、首次阶段、直接方法间差中差、阈值四格恒等式、患者去重、缺模型/错误hash/changed stat拒绝、缺预测分母、三seedSD、默认关闭、缓存身份。10,000个人工重采样中9,930个双类有效抽样与AST抽取B原带权秩函数max_abs=0；未生成真实test/validation结果。原模型源码隔离复制仅为未来依赖，未导入或执行。

计时：全量JPEG检查wall **{data['wall_seconds']:.3f}s** / CPU **{data['cpu_seconds']:.3f}s**；最终5张预处理wall {runtime['wall_seconds']:.3f}s / CPU {runtime['cpu_seconds']:.3f}s；模型元数据wall {models['wall_seconds']:.3f}s / CPU {models['cpu_seconds']:.3f}s；最终合成测试wall {tests['wall_seconds']:.3f}s / CPU {tests['cpu_seconds']:.3f}s。上述成功检查合计wall {measured_wall:.3f}s、CPU {measured_cpu:.3f}s，**不是整段会话CPU总量**，不含编辑、最初失败导入及中间修复测试。

所有影像检查串行、单进程、nice15/ionice idle，数值计算线程1。最初sklearn可选依赖带起1个jemalloc辅助线程，计算线程仍1；已记录这一偏差并移除依赖，最终统计及预处理实测进程线程均1。首次torch/libc探测被R外写入守卫拒绝；进程内指定系统soname解决，无安装/共享环境修改。一次新增测试发现整数权重dtype边界并修复，失败日志保留，不冒称首轮全通过。

## 接续边界与交付

入口、冻结JSON、schema、私有清单与所有源码均在R。`COMMANDS.sh preflight`只读小清单/stat；任何其他命令参数拒绝。真实推理/评价开关均false，没有后台任务。后续先owner资源交接，再8张/1槽真实forward及B兼容性验收，人工交接通过后才扩完整111槽。缓存键绑定模型tensor、输入/预处理/源码/head/FP32/eval/batch/device，错误hash、partial或身份冲突拒绝覆盖；详见RUNBOOK.md。**GPU/真实模型forward与兼容性验收、真实test预测/指标全部NOT_RUN。**

分享包只含匿名汇总、schema、合成测试、无副作用代码及指纹；精确路径、patient/Study映射、标签、checkpoint索引留private。包SHA、成员manifest与逐项安全解包结果分别为chexpert_test_preparation_light.tar.gz.sha256、package_members.json、package_validation.json。包完整性不是科学结果验证。准备完成后停止，不迁移、不训练、不重跑validation、不修复CT/MIMIC、不建立等待或自动评价队列。
'''
    (R/'REPORT.md').write_text(report)
    write('completion.json',{'status':'COMPLETE_CPU_PREPARATION_STOPPED','finished_utc':utc(),'evaluation_plan_frozen_utc':plan['frozen_utc'],'data':'PASS','view_validation':'PASS','preprocessing_CPU':'PASS','model_assets':'PASS_METADATA_ONLY','thresholds':'PASS','synthetic_tests':tests['tests_run'],'synthetic_status':'PASS','real_model_loads':0,'real_forward_calls':0,'GPU_used':False,'real_test_metrics_generated':False,'validation_recomputed':False,'new_training':False,'background_queue_created':False,'future_forward_acceptance':'NOT_RUN','future_device_owner':'UNASSIGNED','future_config_enabled':False,'AP_PA':'NOT_PROVIDED','B2_test_status':'WAITING_ASSET','remaining':'future owner resource handoff, small true forward/B compatibility acceptance, then separately authorized full inference/evaluation','package_validation':'separate package_validation.json generated after archive construction','scope_limitations':['checkpoint current contents not loaded/rehash verified','AP/PA subtype absent','no cross-subset patient crosswalk','initial optional allocator helper thread recorded and removed']})
    # The share allowlist deliberately excludes all private files, raw docs and logs.
    share=R/'share';allow=['REPORT.md','RUNBOOK.md','view_policy.json','view_rule_validation.json','data_readiness.json','model_asset_readiness.json','evaluation_plan.json','cpu_tests.json','statistics_schema.json','completion.json','input_fingerprints.json','source_fingerprints.json','config_fingerprints.json','configs/future_inference.disabled.json','evidence/B2_overlap.json','evidence/public_sources.json','evidence/preprocessing_cpu_acceptance.json','evidence/preprocessing_extraction.json','evidence/B_rank_source.json','evidence/synthetic_B_rank_compatibility.json','evidence/subset_identity_check.json','evidence/selection_membership.json','evidence/MAS_T0_identity.json','evidence/runtime_boundary_correction.json','evidence/handoff_data_stat.json','evidence/disabled_entry_preflight.json','src/core.py','src/evaluation.py','src/future_entry.py','src/original_preprocessing.py','src/original_statistics.py','tests/test_cpu.py']
    replacements={str(R):'<R>',str(B2):'<B2>',str(B):'<B>',str(I):'<I>',str(P):'<PROJECT>'}
    for rel in allow:
        src=R/rel;dest=share/rel;dest.parent.mkdir(parents=True,exist_ok=True);text=src.read_text()
        for a,b in replacements.items():text=text.replace(a,b)
        dest.write_text(text)
    # Portable runtime removes all server/source roots; shared CPU tests remain runnable.
    text=(R/'src/runtime.py').read_text();tree=ast.parse(text);pieces=[]
    for node in tree.body:
        if isinstance(node,(ast.Import,ast.ImportFrom,ast.FunctionDef)) or (isinstance(node,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='R' for t in node.targets)):
            pieces.append(ast.get_source_segment(text,node))
    (share/'src/runtime.py').write_text('"""Portable share runtime; private source roots intentionally absent."""\n'+'\n\n'.join(pieces)+'\n')
    write('share/model_slots_anonymous.json',[{k:s[k] for k in ['slot_id','key','seed','stage','method_parameters','model_tensor_sha256','completion_confirmed','stat_matches_frozen','existing_hashes_agree','learned_classes']} for s in slots])
    (share/'README.md').write_text('This is the anonymous preparation share package. No images, patient identifiers, private paths, weights or real predictions are included. Server input/source digests refer to the sealed server edition; portable runtime has its own package digest. Real preflight/inference needs the private server assets and a future owner handoff. Synthetic tests can run with the existing numpy environment and CPU thread limits; never activate real execution from this package. The original model dependency package stays private on the server.\n')
    # Check contents for identifiers, server paths and credentials before archiving.
    forbidden=re.compile(r'patient[0-9]+|@SHARED_STORAGE@/users/|/home/liujiax/|[?&]sig=|-----BEGIN .*PRIVATE KEY',re.I)
    payload=[]
    for p in sorted(share.rglob('*')):
        if not p.is_file():continue
        assert not p.is_symlink();assert p.suffix in ['.json','.md','.py']
        assert not forbidden.search(p.read_text()),str(p)
        payload.append({'name':str(p.relative_to(share)),'bytes':p.stat().st_size,'sha256':sha(p)})
    write('share/MANIFEST.json',{'scope':'all payload files except MANIFEST itself; archive SHA and outer package_members.json cover MANIFEST','files':payload})
    archive=R/'chexpert_test_preparation_light.tar.gz'
    with tarfile.open(archive,'w:gz') as tar:
        for p in sorted(share.rglob('*')):
            if p.is_file():tar.add(p,arcname=str(p.relative_to(share)),recursive=False)
    digest=sha(archive);(R/'chexpert_test_preparation_light.tar.gz.sha256').write_text(digest+'  '+archive.name+'\n')
    members=[];extract=R/'package_verification/extracted';extract.mkdir(parents=True,exist_ok=True)
    with tarfile.open(archive,'r:gz') as tar:
        seen=set()
        for member in tar.getmembers():
            name=PurePosixPath(member.name)
            assert member.isfile() and not name.is_absolute() and '..' not in name.parts and member.name not in seen
            seen.add(member.name);dest=extract/member.name;assert dest.resolve().is_relative_to(extract)
            blob=tar.extractfile(member).read();assert len(blob)==member.size and member.size<2_000_000
            dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(blob)
            members.append({'name':member.name,'bytes':len(blob),'sha256':hashlib.sha256(blob).hexdigest(),'safe_relative_regular_file':True})
    expected=read(extract/'MANIFEST.json')['files'];idx={q['name']:q for q in members}
    assert set(idx)=={q['name'] for q in expected}|{'MANIFEST.json'}
    for q in expected:assert all(idx[q['name']][k]==q[k] for k in ['bytes','sha256'])
    write('package_members.json',{'archive_sha256':digest,'members':members})
    write('package_validation.json',{'status':'PASS','utc':utc(),'archive':archive.name,'sha256':digest,'bytes':archive.stat().st_size,'member_count':len(members),'payload_files_checked':len(expected),'every_member_bytes_sha256_checked':True,'duplicate_members':0,'unsafe_paths_links_devices':0,'sensitive_pattern_matches':0,'images_predictions_weights_included':False,'safe_extraction_actually_performed':True,'real_models_or_GPU_checked':False,'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu})
    # Non-recursive delivery manifest excludes itself, archive verification duplicate tree and share staging.
    server=[]
    for p in sorted(R.rglob('*')):
        if p.is_file() and not p.is_relative_to(share) and not p.is_relative_to(R/'package_verification') and p.name!='server_manifest.json':server.append({'path':str(p.relative_to(R)),'bytes':p.stat().st_size,'sha256':sha(p)})
    write('server_manifest.json',{'generated_utc':utc(),'files':server,'scope':'all server deliverables except this self-manifest and duplicated share/extraction staging; no external data content hashed here'})
    print('COMPLETE_CPU_PREPARATION_STOPPED',archive.name,archive.stat().st_size,digest,len(members),flush=True)
if __name__=='__main__':main()
