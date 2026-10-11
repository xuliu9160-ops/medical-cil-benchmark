from common import *
import collections,tarfile,tempfile,shutil

def main():
 cohort=read(R/'private/cohort.before_decode.json');qcs={c['file']:read(R/'private/qc'/(c['file']+'.json')) for c in cohort}
 groups=collections.defaultdict(list)
 for c in cohort:
  q=qcs[c['file']]
  if q['status']=='PASS':groups[q['content_sha256']].append(c)
 duplicates=[g for g in groups.values() if len(g)>1];dupnames={c['file'] for g in duplicates for c in g};excluded=[];included=[]
 for c in cohort:
  q=qcs[c['file']]
  if c['file'] in dupnames:excluded.append({'file':c['file'],'reason':'exact_duplicate_content_group_all_excluded'})
  elif q['status']!='PASS':excluded.append({'file':c['file'],'reason':q.get('reason',q['status'])})
  else:included.append({**c,'cache_path':q['cache_path'],'cache_sha256':q['cache_sha256'],'content_sha256':q['content_sha256']})
 write('private/duplicate_content_groups.json',[{'files':[c['file'] for c in g],'patients':sorted({c['patient_id'] for c in g}),'label_conflict':len({json.dumps(c['targets'],sort_keys=True) for c in g})>1} for g in duplicates]);write('private/cohort.frozen.json',included);write('private/exclusions.frozen.json',excluded)
 mapping=read(R/'label_mapping.frozen.json');support=[]
 for d in mapping['targets']:
  valid=[c for c in included if c['targets'][d] is not None];pos=[c for c in valid if c['targets'][d]==1];neg=[c for c in valid if c['targets'][d]==0]
  support.append({'disease':d,'valid_scans':len(valid),'valid_patients':len({c['patient_id'] for c in valid}),'positive_scans':len(pos),'negative_scans':len(neg),'positive_patients':len({c['patient_id'] for c in pos}),'negative_patients':len({c['patient_id'] for c in neg}),'unknown_scans':len(included)-len(valid),'input_exclusions':len(excluded),'AUROC_support':'PASS' if pos and neg else 'NA'})
 csvwrite('outputs/label_support.frozen.csv',support)
 counts={'released_scans':len(cohort),'released_patients':len({c['patient_id'] for c in cohort}),'included_scans':len(included),'included_patients':len({c['patient_id'] for c in included}),'excluded_scans':len(excluded),'official_split_release':dict(collections.Counter(c['official_split'] for c in cohort)),'official_split_included':dict(collections.Counter(c['official_split'] for c in included)),'decode_PASS':sum(q['status']=='PASS' for q in qcs.values()),'decode_quarantined':sum(q['status']!='PASS' for q in qcs.values()),'duplicate_content_groups':len(duplicates),'label_conflicting_content_groups':sum(len({json.dumps(c['targets'],sort_keys=True) for c in g})>1 for g in duplicates),'QC_advisory_body':dict(collections.Counter(q['preprocessing']['body_box_verdict'] for q in qcs.values() if q['status']=='PASS')),'QC_advisory_orientation':dict(collections.Counter(q['orientation']['verdict'] for q in qcs.values() if q['status']=='PASS')),'QC_advisory_air_peak':dict(collections.Counter(q['air_peak']['verdict'] for q in qcs.values() if q['status']=='PASS'))}
 primary=any(r['AUROC_support']=='PASS' for r in support if r['disease'] in ['Cardiomegaly','Pleural Effusion'])
 readiness={'utc':utc(),'status':'PASS_WITH_RECORDED_EXCLUSIONS' if primary and included else 'BLOCKED','counts':counts,'label_support':support,'input_manifest_sha256':sha(R/'private/cohort.frozen.json'),'label_mapping_sha256':sha(R/'label_mapping.frozen.json'),'preprocessing_sha256':sha(R/'preprocessing.frozen.json'),'official_checksum':'MD5 matched per PASS file against pre-existing Zenodo download record; CSV 7/7 matched','local_SHA256':'identity recorded, not called upstream SHA256 verification','patient_mapping':'Summary MRN_DEID exact-joined to metadata, Extrema and Indications; unique NoteAcc/VolumeAcc','reference':'report extracted binary labels','GPU':'HELD_BY_LATEST_USER_INSTRUCTION','evaluation_complete':False,'training_updates':0}
 write('DATA_READINESS.json',readiness)
 text='# RAD CPU数据资格核验\n\n'+f"状态：{readiness['status']}。全量处理 {len(cohort)} 份；纳入 {len(included)} 份、{counts['included_patients']} 名患者；统一排除 {len(excluded)} 份。\n\n"+'上游MD5按Zenodo逐文件记录核验；NPZ全成员CRC、解码和本地SHA与缓存身份保存在private/qc。官方train/valid/test原归属保留，全体是本项目的外部队列，并非官方独立test。\n\n'+'标签为SARLE报告抽取二值；CM=cardiomegaly*heart，PE及肺部补充标签只使用明确肺部位置。Lung Opacity为有说明的操作性映射。\n\n'+'发布数组已有HU截断[-1000,1000]与0.8mm重采样；IPL三轴翻转至SAR，再复用body bbox→112³→int16→FP32链，无新窗口、归一化或spacing重采样。原始affine不可用，未伪造。\n\n'+'技术回归、病例级QC、重复内容与冲突处置均有独立记录。GPU数值验收、正式预测及CT/双来源统计未执行。\n'
 (R/'DATA_READINESS.md').write_text(text)
 models=read(R/'evidence/model_identity_acceptance.json')
 completion={'utc':utc(),'scope':'CPU_READINESS_ONLY','CPU':'COMPLETE','data_qualification':readiness['status'],'checkpoint_identity':'COMPLETE','logical_slots':models['logical_slots'],'unique_full_model_input_identities':models['unique_full_model_input_identities'],'thresholds':60,'GPU_acceptance':'NOT_RUN_USER_HOLD','RAD_inference':'NOT_RUN_USER_HOLD','CT_statistics':'NOT_RUN_NO_PREDICTIONS','two_source_statistics':'NOT_RUN_NO_RAD_PREDICTIONS','full_evaluation':'INCOMPLETE','training_updates':0,'model_forward_calls':0,'GPU_batches':0,'continual_monitoring':False}
 write('completion.json',completion)
 (R/'REPORT.md').write_text('# RAD外部评价：CPU阶段交付\n\n'+f"R：`{R}`。本次完成CPU数据资格工作，完整外部评价尚未完成。用户最后指示GPU正被占用，因此GPU验收、63逻辑槽推理及统计均保持暂停，不自动抢占或启动。训练updates=0。\n\n"+text.split('\n\n',1)[1]+f"\n模型目录核验：{models['logical_slots']}逻辑槽、{models['unique_full_model_input_identities']}个完整模型/输入身份。CT dev首次合法阶段的60个90%敏感度/Youden工作点已从V2封存文件精确继承，两池12个选择身份已核对V2原锁。不得按RAD结果改模型、映射、阈值或输入。\n\n"+'本方案制定时CheXpert E/X结果已经可见。既有RAD记录访问时间及训练来源审计见evidence/history_audit.json；不声称整项研究未看过外部结果。CXR无需重跑。\n\n'+'本轮没有外部性能实测，因此不对MAS保持方向、工作点变化或选择迁移作结果结论。后续需先解除用户GPU暂停，再做已冻结数值验收、有限推理及患者簇统计。CPU作业完成自动退出。\n')
 # Independent recount directly from frozen serialized queue and masks, not from support variables.
 frozen=read(R/'private/cohort.frozen.json');checks=[]
 for row in csv.DictReader((R/'outputs/label_support.frozen.csv').open()):
  d=row['disease'];p=sum(x['targets'][d]==1 for x in frozen);n=sum(x['targets'][d]==0 for x in frozen);assert p==int(row['positive_scans']) and n==int(row['negative_scans']);assert p+n==int(row['valid_scans']);checks.append({'disease':d,'recount_matches':True})
 write('evidence/independent_CPU_aggregation.json',{'status':'PASS','checks':checks,'performance_reaggregation':'NA_NO_PREDICTIONS','negative_flip_identity':'NA_NO_PREDICTIONS'})
 # Explicit public allowlist: no raw labels, case identifiers, images, weights or predictions.
 public=['REPORT.md','DATA_READINESS.md','DATA_READINESS.json','completion.json','authorization.json','label_mapping.frozen.json','preprocessing.frozen.json','selection_mapping.frozen.json','model_aliases.frozen.json','statistics_plan.frozen.json','outputs/label_support.frozen.csv','outputs/internal_CT_thresholds.frozen.csv','outputs/model_matrix.csv','evidence/model_identity_acceptance.json','evidence/independent_CPU_aggregation.json','evidence/technical_numeric_acceptance.json','evidence/technical_visual_acceptance.json']
 public += [str(p.relative_to(R)) for p in (R/'src').glob('*.py')]
 manifest={n:sha(R/n) for n in public};write('package_manifest.json',manifest)
 package=R/'rad_CPU_readiness_light.tar.gz'
 with tarfile.open(package,'w:gz') as tar:
  for n in public+['package_manifest.json']:tar.add(R/n,arcname=n,recursive=False)
 (R/'rad_CPU_readiness_light.tar.gz.sha256').write_text(sha(package)+'  '+package.name+'\n')
 with tempfile.TemporaryDirectory(dir=R/'private') as td:
  root=pathlib.Path(td)
  with tarfile.open(package,'r:gz') as tar:
   for m in tar.getmembers():assert m.isfile() and not m.issym() and not m.islnk() and not pathlib.PurePosixPath(m.name).is_absolute() and '..' not in pathlib.PurePosixPath(m.name).parts
   tar.extractall(root,filter='data')
  saved=read(root/'package_manifest.json');assert set(saved)==set(public)
  assert {str(p.relative_to(root)) for p in root.rglob('*') if p.is_file()}==set(saved)|{'package_manifest.json'}
  for n,h in saved.items():assert sha(root/n)==h
 write('package_validation.json',{'status':'PASS','safe_extraction':True,'regular_files_only':True,'full_manifest_coverage':'all payload files; manifest itself covered by external archive SHA256','payload_files':len(public),'package_sha256':sha(package),'privacy':'explicit allowlist excludes private/ and per-case identifiers','performance_validation':'NA_NO_PREDICTIONS'})
if __name__=='__main__':main()
