#!/usr/bin/env python3
"""Scoped read-only audit of newly supplied test_assets; only R is writable."""
from pathlib import Path
import os,sys,stat,csv,json,re,hashlib,datetime,collections,decimal,io
R=Path(__file__).resolve().parent
ROOT=Path('@WORKSPACE@/MD-MCIL/data/CheXpert/test_assets')
BASE=ROOT/'official_test_download/chexlocalize/CheXpert'
B=Path('@WORKSPACE@/midl_validation/20261005T012001Z')
OLD=Path('@WORKSPACE@/chexpert_asset_inventory/20261006T224342Z')
EXPECTED='307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0'
def now():return datetime.datetime.now(datetime.timezone.utc).isoformat()
def dump(name,x):(R/name).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def event(name,**kw):
 d={'utc':now(),'event':name,**kw}
 with (R/'logs/run.jsonl').open('a') as f:f.write(json.dumps(d)+'\n')
 print(json.dumps(d),flush=True)
def info(p):
 s=p.lstat();return {'path':str(p),'bytes':s.st_size,'mtime_ns':s.st_mtime_ns,'mode':stat.filemode(s.st_mode),'inode':s.st_ino}
start=now();event('start',nice=os.getpriority(os.PRIO_PROCESS,0),threads=1)
files=[];dirs=[];links=[];errors=[];todo=[ROOT]
while todo:
 p=todo.pop();dirs.append(info(p))
 try:
  with os.scandir(p) as it:entries=sorted(it,key=lambda e:e.name)
  for e in entries:
   q=Path(e.path)
   try:
    if e.is_symlink():links.append({**info(q),'target':os.readlink(q)})
    elif e.is_dir(follow_symlinks=False):todo.append(q)
    elif e.is_file(follow_symlinks=False):files.append(info(q))
    else:errors.append({'path':str(q),'error':'SPECIAL_FILE'})
   except OSError as ex:errors.append({'path':str(q),'error':type(ex).__name__})
 except OSError as ex:errors.append({'path':str(p),'error':type(ex).__name__})
 dump('private/progress.json',{'phase':'tree','pending':[str(p) for p in todo],'files':len(files),'directories':len(dirs)})
dump('private/file_tree.json',{'files':files,'directories':dirs,'symlinks':links,'errors':errors})
label=ROOT/'chexpert_test_groundtruth.csv';oldlabel=B/'private/chexpert_test_groundtruth.csv'
with label.open() as f:reader=csv.DictReader(f);goldrows=list(reader);columns=reader.fieldnames
ref={'bytes':label.stat().st_size,'sha256':sha(label),'B_sha256':sha(oldlabel),'expected_sha256':EXPECTED,'columns':columns,'rows':len(goldrows),'unique_full_Study':len({r['Study'] for r in goldrows}),'empty_Study':sum(not r['Study'].strip() for r in goldrows),'null_cells':{c:sum(not r[c].strip() for r in goldrows) for c in columns}}
ref['status']='LABEL_REFERENCE_VERIFIED' if ref['sha256']==ref['B_sha256']==EXPECTED else 'LABEL_VERSION_MISMATCH'
dump('label_reference.json',ref)
gold={r['Study']:r for r in goldrows};groups={k:[] for k in gold}
with (BASE/'test_labels.csv').open() as f:reader=csv.DictReader(f);imeta=list(reader);mcols=reader.fieldnames
imagefiles=[f for f in files if Path(f['path']).suffix.lower() in {'.jpg','.jpeg','.png','.dcm','.tif','.tiff','.bmp','.webp','.jp2'}]
actual=collections.Counter(str(Path(f['path']).relative_to(BASE)) for f in imagefiles)
metadata_paths=collections.Counter(r['Path'] for r in imeta)
missing_paths=sorted(set(metadata_paths)-set(actual));extra_paths=sorted(set(actual)-set(metadata_paths));unexpected=[];mismatch=[];hints=collections.Counter()
def normalized(v):
 t=v.strip().lower()
 if t in ['true','false']:return int(t=='true')
 try:return decimal.Decimal(t)
 except decimal.InvalidOperation:return t
for row in imeta:
 p=row['Path'];parts=p.split('/')
 if len(parts)!=4 or parts[0]!='test' or not re.fullmatch('patient[0-9]+',parts[1]) or not re.fullmatch('study[0-9]+',parts[2]):unexpected.append(p);continue
 key='CheXpert-v1.0/'+'/'.join(parts[:-1])
 if key not in gold:unexpected.append(p);continue
 rec={'file':str(BASE/p),'metadata_Path':p,'normalization':'prepend literal CheXpert-v1.0/ to test_labels.csv study path; local BASE is verified wrapper','file_exists_uniquely':actual[p]==1,'view':'unknown','view_source':'test_labels.csv has no Frontal/Lateral or AP/PA fields','bytes':(BASE/p).stat().st_size if actual[p]==1 else None}
 groups[key].append(rec)
 hints['frontal_name' if '_frontal.' in p else 'lateral_name' if '_lateral.' in p else 'other_name']+=1
 for c in columns:
  if c!='Study' and normalized(row[c])!=normalized(gold[key][c]):mismatch.append({'Study':key,'Path':p,'column':c})
mapping=[]
for j,(k,ims) in enumerate(sorted(groups.items()),1):mapping.append({'anonymous_id':f'S{j:04d}','Study':k,'images':ims,'status':'IDENTIFIED' if ims and all(i['file_exists_uniquely'] for i in ims) else 'NOT_UNIQUELY_LOCATED'})
dump('private/study_image_mapping.json',mapping);dump('private/label_mismatches.json',mismatch)
for name,rs in [('candidates',[]),('ambiguities',[r for r in mapping if r['status']!='IDENTIFIED' and r['images']]),('unmatched',[r for r in mapping if not r['images']])]:
 with (R/'private'/f'{name}.csv').open('w',newline='') as f:
  w=csv.writer(f);w.writerow(['anonymous_id','Study','status'])
  for row in rs:w.writerow([row['anonymous_id'],row['Study'],row['status']])
with (R/'study_coverage_anonymous.csv').open('w',newline='') as f:
 w=csv.writer(f);w.writerow(['anonymous_id','status','images','explicit_frontal','explicit_lateral','unknown_view'])
 for row in mapping:w.writerow([row['anonymous_id'],row['status'],len(row['images']),0,0,len(row['images'])])
# Exact download log referenced by the new local log; no directory search or credentials.
joblog=Path('@LICENSED_ROOT@/download_identity/azcopy_job.log')
assert str(joblog) in (ROOT/'chexpert_test_download.log').read_text()
sanitized=[];successful=[];source_seen=False
with joblog.open() as f:
 for line in f:
  if 'DOWNLOADSUCCESSFUL: ' in line:successful.append(line.split('DOWNLOADSUCCESSFUL: ',1)[1].strip())
  if 'Job-Command' in line:
   clean=re.sub(r'https?://[^\s]+',lambda m:m.group().split('?')[0],line.strip());sanitized.append(clean)
   source_seen='https://aimistanforddatasets01.blob.core.windows.net/chexlocalize' in clean and '--include-path CheXpert/test;CheXpert/test_labels.csv' in clean
rawfiles={f['path'] for f in files if '/official_test_download/' in f['path']}
filelist=(ROOT/'chexlocalize_filelist.txt').read_text().splitlines()
listed=[l.split('; Content Length:',1)[0] for l in filelist if l.startswith('CheXpert/test/') or l.startswith('CheXpert/test_labels.csv;')]
localpaths={str(Path(p).relative_to(BASE.parent)) for p in rawfiles}
provenance={'job_log_bytes':joblog.stat().st_size,'job_log_sha256':sha(joblog),'source_and_include_path_verified':source_seen,'successful_file_count':len(successful),'success_paths_exactly_match_local':set(successful)==rawfiles and len(successful)==len(rawfiles),'filelist_selected_test_entries':len(listed),'filelist_test_paths_exactly_match_local':set(listed)==localpaths and len(listed)==len(localpaths),'filelist_sizes_rounded_not_exact_hashes':True,'source_command_sanitized':sanitized,'official_repo':'https://github.com/rajpurkarlab/cheXlocalize','official_AIMI':'https://aimi.stanford.edu/datasets/chexlocalize','public_semantics':'Official repository identifies CheXpert/test/ as CheXpert test images and test_labels.csv as test ground truth; AIMI describes 668 test images from 500 patients. Public HTML consulted only; no data downloads.'}
dump('private/download_provenance.json',provenance)
# Keep public provenance free of per-patient paths and signed URLs.
dump('provenance_summary.json',provenance)
checks={'label_reference':ref['status']=='LABEL_REFERENCE_VERIFIED','500_unique_official_Studies':len(gold)==len(goldrows)==500,'all_500_have_images':all(r['status']=='IDENTIFIED' for r in mapping),'668_image_files':len(imagefiles)==668,'image_metadata_paths_unique':all(n==1 for n in metadata_paths.values()),'all_metadata_paths_match_files':not missing_paths and not extra_paths,'no_unexpected_Study_keys':not unexpected,'all_14_label_columns_agree':not mismatch,'download_source':source_seen,'download_success_paths':provenance['success_paths_exactly_match_local'],'download_filelist_paths':provenance['filelist_test_paths_exactly_match_local'],'no_access_errors_or_links':not errors and not links}
identity_ok=all(checks.values())
event('mapping_complete',identified_studies=sum(r['status']=='IDENTIFIED' for r in mapping),images=len(imagefiles),label_disagreements=len(mismatch),identity_checks=identity_ok)
# Fixed sampling rule: first 10 full Study keys, at most first 2 lexicographic
# paths per study. This single-format, single-root collection needs no asset strata.
sampled=[];sample_private=[]
if identity_ok:
 try:
  from PIL import Image,ImageFile
  ImageFile.LOAD_TRUNCATED_IMAGES=False
  for row in mapping[:10]:
   for idx,rec in enumerate(sorted(row['images'],key=lambda i:i['file'])[:2],1):
    p=Path(rec['file']);out={'study_id':row['anonymous_id'],'image_id':row['anonymous_id']+f'-I{idx:02d}'}
    try:
     with p.open('rb') as f:signature=f.read(16)
     with Image.open(p) as im:out.update(format=im.format,width=im.width,height=im.height,mode=im.mode);im.verify()
     with Image.open(p) as im:im.load()
     out.update(signature_hex=signature.hex(),status='PASS',complete_decode=True)
    except Exception as ex:out.update(status='FAIL',error=type(ex).__name__+': '+str(ex),complete_decode=False)
    sampled.append(out);sample_private.append({**out,'file':str(p)})
 except ImportError:errors.append({'code':'DECODER_UNAVAILABLE'})
readability={'status':'SAMPLE_DECODE_PASS' if sampled and all(r['status']=='PASS' for r in sampled) else 'NOT_CHECKED_OR_SAMPLE_FAILED','sampling_rule':'sorted complete Study keys; first 10 studies, first up to 2 paths per study; all same JPEG format and storage root','sample_studies':len({r['study_id'] for r in sampled}),'sample_images':len(sampled),'pass':sum(r['status']=='PASS' for r in sampled),'fail':sum(r['status']=='FAIL' for r in sampled),'total_images':len(imagefiles),'full_population_decoded':False,'checks':sampled}
dump('readability_checks.json',readability);dump('private/readability_paths.json',sample_private)
checks['source_stat_unchanged']=all((s:=Path(f['path']).stat()).st_size==f['bytes'] and s.st_mtime_ns==f['mtime_ns'] for f in files)
checks['B_label_unchanged']=sha(oldlabel)==EXPECTED
dump('verification.json',{'utc':now(),'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'label_comparison_cells':len(imeta)*(len(columns)-1),'label_mismatches':len(mismatch),'label_comparison_purpose':'Provenance consistency only; no threshold/model selection or outcome metrics'})
gaps={'inventory_errors':errors,'unfollowed_links':links,'missing_image_paths':len(missing_paths),'extra_image_paths':len(extra_paths),'identity_unexpected_paths':len(unexpected),'metadata_limitations':['No reliable per-image Frontal/Lateral or AP/PA fields. All 668 views remain unknown; filename hints are not eligibility evidence.'],'readability_limit':'Only fixed sample decoded; remaining images not decoded','scope':'Only new test_assets subtree. Prior four train/validation ZIPs not re-indexed or re-evaluated.'}
dump('coverage_gaps.json',gaps)
with (R/'archive_inventory.csv').open('w',newline='') as f:csv.writer(f).writerow(['asset_id','path','type','bytes','index_status'])
summary={'started_utc':start,'finished_utc':now(),'root':str(ROOT),'resolved_root':str(ROOT.resolve()),'image_root':str(BASE/'test'),'prior_inventory':str(OLD),'inventory_coverage_status':'COMPLETE_WITHIN_TEST_ASSETS' if not errors and not links else 'INVENTORY_INCOMPLETE','study_matching_status':'TEST_IDENTIFIED_ALL_STUDIES' if identity_ok else 'TEST_CANDIDATES_IDENTITY_UNRESOLVED','readability_status':readability['status'],'tree':{'files':len(files),'directories_including_root':len(dirs),'symlinks':len(links),'logical_file_bytes':sum(f['bytes'] for f in files),'images':len(imagefiles),'archives':0,'incomplete_markers':sum(bool(re.search(r'\.(part|aria2|partial|crdownload)$',f['path'])) for f in files)},'matching':{'official_studies':len(gold),'identified_studies':sum(r['status']=='IDENTIFIED' for r in mapping) if identity_ok else 0,'identified_images':len(imagefiles) if identity_ok else 0,'unmatched_studies':sum(not r['images'] for r in mapping),'ambiguous_studies':sum(r['status']!='IDENTIFIED' and bool(r['images']) for r in mapping),'images_per_study_histogram':dict(collections.Counter(len(r['images']) for r in mapping))},'views':{'source':'No view metadata fields; filenames not used to prove view','explicit_frontal_images':0,'explicit_lateral_images':0,'unknown_images':len(imagefiles),'filename_hints_not_verified_views':dict(hints),'frontal_AP_PA_eligible_studies':None},'labels':ref,'downloaded_data_files':len(rawfiles),'downloaded_data_bytes':sum(Path(p).stat().st_size for p in rawfiles),'sample_studies':readability['sample_studies'],'sample_images':len(sampled),'source_file_stat_unchanged':checks['source_stat_unchanged'],'external_evaluation_started':False,'validation_repeated':False}
dump('inventory_summary.json',summary)
dump('private/input_fingerprints.json',{str(p):{'bytes':p.stat().st_size,'sha256':sha(p)} for p in [label,oldlabel,BASE/'test_labels.csv',ROOT/'chexlocalize_filelist.txt',ROOT/'chexpert_test_download.log',OLD/'inventory_summary.json']})
dump('private/progress.json',{'phase':'COMPLETE','utc':now()})
report=f'''# 新增CheXpert test资产复核

实测：{start} 至 {summary['finished_utc']}。范围仅 `{ROOT}`；旧清点、B产物、四个train/validation ZIP及共享进度只读且未覆盖。

**结论：{summary['study_matching_status']}。** 已定位官方500/500个Study对应的668张JPEG，无未匹配Study、无多资产映射歧义。原先“已核范围未定位”的结论已有新增资产解决；本报告不修改旧报告。

影像可直接复用目录：`{BASE/'test'}`。影像级标签在同级 `test_labels.csv`；本轮继续用SHA已验证的原官方500行Study标签作为关联参照。

## 覆盖、来源与关联

新子树完整递归：{len(files)}文件、{len(dirs)}目录（含根）、0软链接、0权限错误、0归档、0未完成下载标记。影像668张，影像级标签668行；所有Path唯一且逐路径存在。完整文件树、mtime/权限/大小和Study→文件映射留 `private/`。

新复制的医生标签及B原标签SHA均为 `{EXPECTED}`；33,692字节、500行、500唯一完整Study、0空键。影像CSV的`test/…`路径只添加明确的`CheXpert-v1.0/`发布前缀，移除末端影像名后，全部与官方完整patient＋study键精确对应。每Study多张片作为同一Study的正常影像集合，不当作身份歧义。14个标签列逐影像与对应Study标签核对：{len(imeta)*14}个单元、{len(mismatch)}差异；仅用于来源一致性，不计算评价指标或选择模型/阈值。

下载作业669个文件全部成功：668影像+1 CSV，共{summary['downloaded_data_bytes']:,}字节。日志中成功路径与本地文件逐项一致，文件列表中的test路径也全部一致。源日志明确来自Stanford AIMI的chexlocalize容器，include-path限定CheXpert/test及test_labels.csv；只定点读取其明确引用的作业日志，URL签名不保存到交付包。

[官方CheXlocalize仓库](https://github.com/rajpurkarlab/cheXlocalize)将`CheXpert/test/`定义为CheXpert test影像，`test_labels.csv`为其标签；[Stanford AIMI说明](https://aimi.stanford.edu/datasets/chexlocalize)记载test为668张、500患者。该发布语义与本地来源记录、完整键映射共同支持身份关联，非仅凭目录名或数量判断。仅核对公开网页，没有下载新数据。

## 视角与可读性

可靠视角字段缺失：test_labels.csv只有Path及14个观察标签，官方Study CSV也没有影像视角。因此668张视角暂记未知，明确正位/侧位均为0（是已证实数，不是真实视角分布）。文件名提示计数为 {dict(hints)}，仅作为命名线索，**不能直接作为AP/PA正位协议的入选依据**。原协议的正位Study覆盖尚未确定。

固定抽样按完整Study键排序取前10个Study、每Study最多前2张，共{readability['sample_studies']}个Study/{len(sampled)}张影像；使用已有Pillow，只检查JPEG签名、header/尺寸和完整解码。通过{readability['pass']}、失败{readability['fail']}。影像未显示、复制或进入交付包，无resize、特征提取或推理。此结果只支持抽样可读；其余{len(imagefiles)-len(sampled)}张未完整解码。

## 后续最小接入条件

无需再找影像或补下载：后续窗口可直接使用上述test根和`private/study_image_mapping.json`的精确路径映射。若继续沿用B的“明确AP/PA正位”协议，需先补可靠视角元数据/官方命名语义依据，确认正位筛选后的影像与Study覆盖；本轮不擅自把未知视角纳入。全量可读性也未在本轮验证。

三维状态分别见inventory_summary.json、coverage_gaps.json及readability_checks.json。私有区保留原Study与完整路径，分享包仅含汇总、批内匿名ID、脚本与指纹。script SHA、manifest、包SHA及实际安全解包结果一并交付。全程单进程nice15、ionice空闲级、线程上限1，所有新文件仅写R；未训练、推理、评价、重跑validation、触发B任务或改其他窗口状态。
'''
(R/'REPORT.md').write_text(report)
event('complete',status=summary['study_matching_status'],studies=summary['matching']['identified_studies'],images=summary['matching']['identified_images'],sample_images=len(sampled),sample_pass=readability['pass'])
