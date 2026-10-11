"""One process, sequential JPEG checks. Never imports legacy evaluation scripts."""
import os,time,csv,collections,hashlib,io,ast,textwrap
from pathlib import Path
from runtime import *
from core import CLASSES,parse_label,filename_view,first_legal_stage,canonical_digest

def source_copy(src, dest):
    src=Path(src);dst=R/dest;dst.parent.mkdir(parents=True,exist_ok=True);dst.write_bytes(src.read_bytes())
    return {'source':str(src),'copy':dest,'sha256':sha(src),'stat':stat(src)}

def snapshot_b2():
    records={}
    for rel in ['completion.json','status.json','outputs/B2_completion.json','outputs/B2_asset_audit.json','queue/analysis_external_pairs.json','queue/identity.json','queue/launch.json']:
        p=B2/rel;records[rel]={'stat':stat(p),'sha256':sha(p),'content':read(p)}
    locklist=[];locks=Path('/proc/locks').read_text()
    for p in sorted((B2/'queue').glob('*.lock')):
        s=p.stat(); token=f'{os.major(s.st_dev):02x}:{os.minor(s.st_dev):02x}:{s.st_ino}'
        locklist.append({'path':str(p),'stat':stat(p),'kernel_matching_locks':[x for x in locks.splitlines() if token in x]})
    write('private/B2_initial_snapshot.json',{'utc':utc(),'records':records,'locks':locklist,'output_filenames':sorted(p.name for p in (B2/'outputs').iterdir())})
    write('evidence/B2_overlap.json',{'checked_utc':utc(),'B2_completion_utc':records['outputs/B2_completion.json']['content']['utc'],'test_status':records['outputs/B2_completion.json']['content']['test_status'],'conclusion':'NO_TEST_START_RECORDED_IN_DESIGNATED_B2_ARTIFACTS','overlap':'same original 111 slots; prior validation and statistics only; no test predictions or metrics read','dependency':'R supplies prepared test and revised view policy to B2 owner; no trigger, queue/lock changes or duplicate inference','scope':'bounded observation of named registry, locks and designated output directory, not a server-wide absence proof'})

def freeze():
    protocol=read(P/'data/benchmark_v0.2.0/protocol.json')
    inputs=[]
    for rel in ['asset_catalog.json','asset_catalog_with_state.json','evaluation_plan.json','evidence/B_preprocessing_acceptance.json','evidence/B_threshold_freeze.json','evidence/B_label_parser_repair.json','outputs/B_internal_study_thresholds.csv','outputs/B_inference_cost.csv','outputs/B_completion.json','private/valid.csv','private/B_validation_records.json','private/chexpert_test_groundtruth.csv']:
        inputs.append(source_copy(B/rel,'private/inherited/B/'+rel))
    for rel in ['REPORT.md','inventory_summary.json','verification.json','coverage_gaps.json','private/study_image_mapping.json','private/input_fingerprints.json']:
        inputs.append(source_copy(I/rel,'private/inherited/I/'+rel))
    inputs.append(source_copy(P/'data/benchmark_v0.2.0/protocol.json','private/inherited/protocol.json'))
    for p in [P/'CURRENT_STATUS.md',P/'code/RE-MCIL/STATE.md',P/'code/RE-MCIL/MD-MCIL_MASTER_BRIEF.md',P/'independent_runs/isbi_multiseed_20260928T034920Z/README.md',P/'independent_runs/isbi_multiseed_20260928T034920Z/evidence/PROGRESS_ASSET_INDEX.json']:
        inputs.append({'source':str(p),'sha256':sha(p),'stat':stat(p),'purpose':'project instructions/progress/evidence navigation read only'})
    src=B/'code/formal/src/remcil/data/manifest_dataset.py';text=src.read_text();tree=ast.parse(text)
    wanted=['Letterboxed','letterbox_uint8','decode_radiograph_uint8'];parts=[]
    for name in wanted:
        node=next(n for n in tree.body if getattr(n,'name',None)==name);parts.append(ast.get_source_segment(text,node))
    klass=next(n for n in tree.body if getattr(n,'name',None)=='Radiograph2DLoader');method=next(n for n in klass.body if getattr(n,'name',None)=='_normalise')
    body='from __future__ import annotations\nfrom typing import NamedTuple, Any\nfrom pathlib import Path\nimport torch\nPAD_VALUE = 0\n\n'+'\n\n'.join(parts)+'\n\nclass Radiograph2DLoader:\n    size=224\n    mean=.5\n    std=.25\n'+textwrap.indent(textwrap.dedent(ast.get_source_segment(text,method)),'    ')+'\n'
    (R/'src/original_preprocessing.py').write_text(body)
    inputs.append(source_copy(src,'private/inherited/manifest_dataset.py'))
    write('evidence/preprocessing_extraction.json',{'source_sha256':sha(src),'extracted_sha256':sha(R/'src/original_preprocessing.py'),'method':'AST selects exactly Letterboxed, letterbox_uint8, decode_radiograph_uint8 and Radiograph2DLoader._normalise; fixed original defaults; no legacy module imports','excluded':'all model/runtime/dataset code; no top-level jobs','B_acceptance_sha256':sha(B/'evidence/B_preprocessing_acceptance.json')})
    write('private/input_fingerprints_initial.json',inputs)
    threshold=sha(B/'outputs/B_internal_study_thresholds.csv');assert threshold=='eacabe4a2076b45346e76d1c9f143c2ad1e1ad572f4720926dba6dcfceb37ba2'
    assert sha(B/'asset_catalog.json')==read(B/'evidence/B_threshold_freeze.json')['model_catalog_sha256']
    plan={'frozen_utc':utc(),'status':'FROZEN_BEFORE_THIS_RUN_TEST_DECODE_AND_ANY_TEST_PREDICTION','prior_access':'I accessed test labels/identities and sampled images before this freeze; B/B2 validation results previously visible. No claim entire study externally unseen. B2 snapshot checked. No actual test outcome used.','scope':{'incremental_configurations':9,'stages':['T0','T1','T2','T3'],'seeds':[2027,2028,2029],'incremental_slots':108,'Joint_endpoints':3,'logical_slots':111,'new_training':False},'classes':[{'name':c,'global_class_id':protocol['global_classes'].index(c),'first_legal_stage':first_legal_stage(protocol,c)} for c in CLASSES],'unit':'Study; classwise max probability over all eligible frontal images; patient cluster for uncertainty','positive_patient_four_cells':'Patient positive if any valid positive Study for disease. Old/new detection = any eligible positive Study detected at fixed threshold. Unknown Studies never negative. Study operating points reported separately.','label_rules':'explicit 0/1 numeric and boolean; -1/blank/unknown masked; only learned classes; AP and AUROC NA if either class absent; ECE/Brier defined with observed labels even single class; missing predictions invalidate that metric row rather than silently reducing cohort','preprocessing':'exact B decoder and normalise; L, bilinear longest224, centered zero padding, uint8/255 mean.5 std.25 single channel','forward':{'eval':True,'deterministic':True,'order':'lexicographic full metadata Path','batch':8,'precision':'FP32','autocast':False,'TF32':False,'sigmoid_once':True,'TTA':False,'device':'UNASSIGNED_OWNER_HANDOFF_REQUIRED'},'thresholds':{'source':'B internal MIMIC dev first legal stage Study max','sha256':threshold,'rows_expected':300,'keys':['key','seed','class_id','point'],'points':['sensitivity90','youden'],'subsequent_stages':'same exact frozen threshold','positive_rule':'probability >= threshold','refit_or_calibration':False,'warning':'internal empirical sensitivity90 does not guarantee external sensitivity 90%'},'Joint':{'own_endpoint':'own frozen Joint thresholds only, distinct table','shared_old_comparison':'separate table; each pair cites frozen old model/seed/class/point row; no fit','retention':'NA; offline endpoint only'},'metrics':['AP','AUROC','ECE','Brier','support','sensitivity','specificity'],'calibration':{'bins':10,'edges':[x/10 for x in range(11)],'closure':'left closed right open; last includes 1','B_semantics':True},'retention':{'definition':'signed final minus first legal stage','Consolidation':'T3 first; NO_POST_INTRODUCTION_WINDOW, not zero-success','focus':['Cardiomegaly','Pleural Effusion']},'primary':{'method':'mas_lambda_0p25','reference':'mas','source':'CXR','disease':'Cardiomegaly','metric':'AUROC','contrast':'(AUROC_T3-AUROC_tau)_.25 - (AUROC_T3-AUROC_tau)_1','tau':'T0','direct_paired_contrast_CI':True},'secondary':{'disease':'Pleural Effusion','tau':'T2','same_method_contrast':True,'supplemental':['mas_lambda_0p5 versus mas','other fixed 111-slot methods'],'operating_points':'paired final-minus-first sensitivity/specificity; paired difference of those changes; positive-patient 2x2 and distinct lost/all-positive vs lost/old-TP'},'bootstrap':{'primary_paired_repetitions':10000,'descriptive_repetitions':1000,'seed':271828,'descriptive_seed':314159,'rng':'numpy default_rng PCG64 multinomial patient multiplicities; sorted full eligible patient population including all-unknown-label patients','sharing':'one 10000-draw patient index matrix shared across every method, stage, class and model seed; a separate shared 1000 matrix for descriptive summaries','confidence':.95,'quantiles':[.025,.975],'quantile_method':'linear','valid_required_fraction':.9,'invalid':'no positive/no negative/missing endpoint -> invalid draw; report valid/invalid; fewer than 9000 or 900 respectively -> NA CI','patient_uncertainty':'conditional on trained models; not training-seed uncertainty'},'seed_summary':'each seed separately then mean and sample SD ddof=1 across all 3; no pooling; incomplete triplet -> NA aggregate with available count','multiplicity':'single named primary contrast evaluated per seed; no pooled confirmatory hypothesis test; per-seed CIs unadjusted marginal. PE secondary and all other contrasts descriptive, no familywise claim.','selection':'only existing internal-dev frozen selection mapping; OUT_OF_PREPARED_MATRIX if absent; no candidate expansion or external winner selection','reporting':'CXR-only retention/capability cost; never double-source Fws/Gamma; validation/test separate; five project classes differ from official competition five (Edema excluded here)','limitations':'No automatic clinical noninferiority or deployment safety conclusion; inherited aspect ratio/padding and unknown AP/PA mix disclosed, no subtype analysis; all exclusions fixed independently of outcome','execution':{'real_model_load':False,'real_inference':False,'real_evaluation':False,'automatic_resume':False}}
    write('evaluation_plan.json',plan)
    write('view_policy.json',{'frozen_utc':utc(),'scope':'independent test only; explicitly authorized limited entry revision from per-image AP/PA metadata to official filename frontal','rule':r'^view[1-9][0-9]*_(frontal|lateral)\.jpg$','case_sensitive':True,'extension':'only observed publisher .jpg format','include':'frontal with exact official source mapping and successful unchanged full decode; validation conflict leaves entry unresolved','exclude':['lateral','unknown filename','label/identity conflict','decode failure','changed source'],'view_source':'official_filename','AP_PA':'NOT_PROVIDED','AP_PA_subgroups':False,'evidence':'evidence/public_sources.json plus B validation metadata cross-check; official README view1_frontal/view2_lateral IDs','not_retroactive':'does not assert original AP/PA metadata existed; does not alter B validation cohort'})
    snapshot_b2()

def validation_check():
    rows=list(csv.DictReader(open(B/'private/valid.csv')));old=read(B/'private/B_validation_records.json');by={q['path']:q for q in old}; assert len(rows)==len(old)==len(by)==234
    counts=collections.Counter();exceptions=[];new=[];previous=[];allindex=[]
    for i,row in enumerate(rows):
        v=filename_view(Path(row['Path']).name);meta=row['Frontal/Lateral'];ap=row['AP/PA'];o=by[row['Path']]
        counts[(v,meta,ap)]+=1
        agrees=(v==meta.lower()) and (v!='frontal' or ap in ['AP','PA']) and len(o['zip_members'])==1
        if not agrees:exceptions.append({'row':i+2,'path':row['Path'],'name_view':v,'metadata':meta,'AP_PA':ap})
        if v=='frontal':new.append(row['Path'])
        if o['frontal'] and len(o['zip_members'])==1:previous.append(row['Path'])
        allindex.append({'row':i+2,'path':row['Path'],'study':'/'.join(row['Path'].split('/')[:-1]),'patient':'/'.join(row['Path'].split('/')[:-2]),'filename_view':v,'Frontal/Lateral':meta,'AP_PA':ap,'B_eligible':o['frontal'],'matches':len(o['zip_members'])})
    write('private/validation_view_index.json',allindex);write('private/validation_view_exceptions.json',exceptions)
    result={'status':'PASS' if not exceptions and set(new)==set(previous) else 'UNRESOLVED_VIEW_CONFLICT','rows':len(rows),'filename_frontal':len(new),'B_original_frontal':len(previous),'exact_set_reproduced':set(new)==set(previous),'confusion':[{'filename':k[0],'Frontal/Lateral':k[1],'AP_PA':k[2],'count':n} for k,n in sorted(counts.items())],'exceptions':len(exceptions),'validation_images_read':0,'validation_inference':False,'csv_sha256':sha(B/'private/valid.csv')}
    write('view_rule_validation.json',result);return result

def data_check(validation):
    from PIL import Image
    started=utc();wall=time.monotonic();cpu=time.process_time()
    mapping=read(I/'private/study_image_mapping.json');goldpath=B/'private/chexpert_test_groundtruth.csv';copy=P/'data/CheXpert/test_assets/chexpert_test_groundtruth.csv';labelpath=BASE/'test_labels.csv'
    expected='307325997d3260cf2a08b7d6314bb5707391fa255cf83cd9427f6d49b15867c0'
    assert sha(goldpath)==sha(copy)==expected and goldpath.stat().st_size==copy.stat().st_size==33692
    gold=list(csv.DictReader(open(goldpath)));lab=list(csv.DictReader(open(labelpath)));gd={q['Study']:q for q in gold};ld={q['Path']:q for q in lab}
    assert len(gd)==len(gold)==len(mapping)==500 and len(ld)==len(lab)==668
    cols=[k for k in gold[0] if k!='Study'];assert len(cols)==14 and set(cols)==set(lab[0])-{'Path'}
    assert {q['Study'] for q in mapping}==set(gd)
    source_before={str(p):{'stat':stat(p),'sha256':sha(p)} for p in [goldpath,copy,labelpath,I/'private/study_image_mapping.json']}
    images=[];seen=set();mismatches=[];cells=0
    for s in sorted(mapping,key=lambda x:x['Study']):
        for item in sorted(s['images'],key=lambda x:x['metadata_Path']):
            meta=item['metadata_Path'];p=Path(item['file']);assert meta in ld and meta.startswith('test/')
            assert 'CheXpert-v1.0/'+str(Path(meta).parent)==s['Study']
            assert p==BASE/meta and p.resolve()==p and not p.is_symlink() and p not in seen;seen.add(p)
            for c in cols:
                cells+=1
                if parse_label(ld[meta][c])!=parse_label(gd[s['Study']][c]):mismatches.append({'path':meta,'class':c})
            images.append({'image_id':meta,'file':str(p),'study':s['Study'],'patient':s['Study'].rsplit('/',1)[0],'view':filename_view(p.name),'view_source':'official_filename','AP_PA':'NOT_PROVIDED','stat_start':stat(p),'I_bytes':item['bytes']})
    assert len(images)==668 and seen=={BASE/q for q in ld}
    write('private/labels14_mismatches.json',mismatches)
    # Freeze exact input list and all start stats before reading a single JPEG.
    write('private/image_identity_initial.json',images)
    for ix,row in enumerate(images):
        p=Path(row['file']);row.update(sha256=None,decode_ok=False,failure=None)
        try:
            blob=p.read_bytes();row['sha256']=hashlib.sha256(blob).hexdigest()
            with Image.open(io.BytesIO(blob)) as im:
                row.update(format=im.format,width=im.width,height=im.height,mode=im.mode,channels=len(im.getbands()))
                if im.format!='JPEG':raise ValueError('not JPEG')
                im.load()
            row['decode_ok']=True;del blob
        except Exception as e:row['failure']=type(e).__name__+': '+str(e)
        row['stat_after_decode']=stat(p)
        if (ix+1)%100==0:print('serial full decode',ix+1,'/668',flush=True)
    for row in images:
        row['stat_end']=stat(row['file']);row['stable']=row['stat_start']==row['stat_after_decode']==row['stat_end']
        row['conflict']=bool(mismatches) or not row['stable'] or row['stat_start']['bytes']!=row['I_bytes']
        row['eligible']=row['view']=='frontal' and row['decode_ok'] and not row['conflict'] and validation['status']=='PASS'
        row['exclusion_reason']=None if row['eligible'] else ('IDENTITY_LABEL_OR_STAT_CONFLICT' if row['conflict'] else 'DECODE_FAILURE' if not row['decode_ok'] else 'VALIDATION_VIEW_UNRESOLVED' if validation['status']!='PASS' else 'LATERAL' if row['view']=='lateral' else 'UNKNOWN_NAME')
    write('private/all_images.json',images)
    for name,predicate in [('frontal_candidates',lambda q:q['view']=='frontal'),('lateral_excluded',lambda q:q['view']=='lateral'),('unknown_names',lambda q:q['view']=='unknown'),('conflicts',lambda q:q['conflict']),('decode_failures',lambda q:not q['decode_ok']),('eligible_frontal',lambda q:q['eligible'])]:write('private/'+name+'.json',[q for q in images if predicate(q)])
    studies=[]
    for key,row in sorted(gd.items()):
        eligible=[x['image_id'] for x in images if x['study']==key and x['eligible']]
        parsed=[parse_label(row[c]) for c in CLASSES]
        studies.append({'study':key,'patient':key.rsplit('/',1)[0],'subset':'test','images':eligible,'eligible':bool(eligible),'labels_raw':{c:row[c] for c in cols},'targets':[v for v,m in parsed],'mask':[m for v,m in parsed]})
    write('private/studies.json',studies);write('private/no_usable_frontal_studies.json',[q for q in studies if not q['eligible']])
    eligible=[q for q in studies if q['eligible']];support={c:{'positive':sum(q['mask'][j] and q['targets'][j]==1 for q in eligible),'negative':sum(q['mask'][j] and q['targets'][j]==0 for q in eligible),'unknown':sum(not q['mask'][j] for q in eligible)} for j,c in enumerate(CLASSES)}
    val=read(R/'private/validation_view_index.json');vpatients={q['patient'] for q in val};tp={q['patient'] for q in studies}
    write('evidence/subset_identity_check.json',{'namespace_rule':'retain CheXpert-v1.0/valid/... versus CheXpert-v1.0/test/...; do not infer cross-subset real identity from numeric suffixes','validation_patients':len(vpatients),'test_patients':len(tp),'full_namespace_intersection':len(vpatients&tp),'cross_subset_real_identity':'NO_TRUSTED_CROSSWALK_AVAILABLE; no asserted identity conflict based on numbers','publisher_release_evidence':'evidence/public_sources.json','validation_test_combined':False})
    finish={p:{'stat':stat(p),'sha256':sha(p)} for p in source_before};write('private/label_input_stability.json',{'start':source_before,'end':finish,'unchanged':source_before==finish})
    result={'status':'PASS' if all(q['decode_ok'] and q['stable'] and not q['conflict'] for q in images) and not mismatches and source_before==finish and validation['status']=='PASS' else 'PARTIAL_OR_UNRESOLVED','started_utc':started,'finished_utc':utc(),'wall_seconds':time.monotonic()-wall,'cpu_seconds':time.process_time()-cpu,'images':len(images),'bytes':sum(q['stat_start']['bytes'] for q in images),'all_studies':len(studies),'all_patients':len(tp),'views':dict(collections.Counter(q['view'] for q in images)),'decode_pass':sum(q['decode_ok'] for q in images),'decode_failures':sum(not q['decode_ok'] for q in images),'changed_files':sum(not q['stable'] for q in images),'conflicts':sum(q['conflict'] for q in images),'eligible_frontal_images':sum(q['eligible'] for q in images),'eligible_studies':len(eligible),'eligible_patients':len({q['patient'] for q in eligible}),'eligible_images_per_study':dict(collections.Counter(len(q['images']) for q in eligible)),'all_images_per_study':dict(collections.Counter(sum(x['study']==q['study'] for x in images) for q in studies)),'no_usable_frontal_studies':sum(not q['eligible'] for q in studies),'study_support':support,'label_comparison_cells':cells,'label_mismatches':len(mismatches),'gold_sha256':expected,'image_label_sha256':sha(labelpath),'private_image_manifest_sha256':sha(R/'private/all_images.json'),'content_list_fingerprint':canonical_digest([(q['image_id'],q['sha256']) for q in images]),'content_hash_scope':'local content identity for later reuse; no independent publisher image SHA available, not proof of authenticity','source_stat_unchanged':all(q['stable'] for q in images) and source_before==finish,'channel_modes':dict(collections.Counter(q.get('mode','FAILED') for q in images)),'unknown_AP_PA':len(images),'real_predictions_generated':0}
    write('data_readiness.json',result);print('data readiness',result['status'],result['eligible_frontal_images'],result['eligible_studies'],result['eligible_patients'],flush=True)

def preprocessing_check():
    import numpy as np
    import torch
    from PIL import Image
    from original_preprocessing import decode_radiograph_uint8,Radiograph2DLoader
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    records=read(R/'private/eligible_frontal.json');selected=[];dims=set()
    for q in records:
        dim=(q['width'],q['height'])
        if dim not in dims:selected.append(q);dims.add(dim)
        if len(selected)==5:break
    out=[]
    for n,q in enumerate(selected):
        p=Path(q['file']);assert stat(p)==q['stat_end'];blob=p.read_bytes();assert hashlib.sha256(blob).hexdigest()==q['sha256']
        orig=decode_radiograph_uint8(io.BytesIO(blob));a=Radiograph2DLoader()._normalise(orig)
        with Image.open(io.BytesIO(blob)) as im:
            im=im.convert('L');scale=224/max(im.size);wh=(max(1,round(im.width*scale)),max(1,round(im.height*scale)));canvas=Image.new('L',(224,224),0);canvas.paste(im.resize(wh,Image.Resampling.BILINEAR),((224-wh[0])//2,(224-wh[1])//2));u=np.array(canvas)
        b=(torch.from_numpy(u).unsqueeze(0).float()/255.-.5)/.25
        err=float((a-b).abs().max());assert torch.equal(a,b) and np.array_equal(orig,u)
        out.append({'sample_index':n,'dimensions':[q['width'],q['height']],'shape':list(a.shape),'max_abs':err,'relative_L2':float(torch.linalg.vector_norm(a-b)/torch.linalg.vector_norm(a)),'uint8_sha256':hashlib.sha256(orig.tobytes()).hexdigest(),'tensor_sha256':hashlib.sha256(a.numpy().tobytes()).hexdigest(),'finite':bool(torch.isfinite(a).all())})
        assert stat(p)==q['stat_end']
    write('evidence/preprocessing_cpu_acceptance.json',{'status':'PASS' if len(out)==5 else 'INCOMPLETE','samples':out,'selection':'first 5 distinct dimension pairs in frozen exact-path order; independent of labels and scores','original_functions':'AST-extracted byte-exact original function bodies with source fingerprints','models_loaded':0,'tensors_or_images_saved':False,'torch_threads':torch.get_num_threads(),'gpu_used':False,'process_thread_names':[(p/'comm').read_text().strip() for p in Path('/proc/self/task').iterdir()]})

def main():
    if (R/"evaluation_plan.json").exists():raise FileExistsError("Plan already frozen; no overwrite or full replay. Use explicit bounded recovery only.")
    guard();start=time.monotonic();cpu=time.process_time();freeze();v=validation_check();data_check(v);preprocessing_check();write('evidence/prepare_runtime.json',{'wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu,'finished_utc':utc(),'processes':1,'threads':1,'nice':os.getpriority(os.PRIO_PROCESS,0),'no_models':True})
if __name__=='__main__':main()
