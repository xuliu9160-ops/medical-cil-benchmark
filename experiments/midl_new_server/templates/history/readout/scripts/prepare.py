from common import *
from dataclasses import asdict
import platform,pandas as pd
runtime();start=time.monotonic();p,v=provider()
assert not (R/'freeze.json').exists(),'freeze immutable; inspect existing batch'
checks={}
for arm in ARMS:
 base=P/f'outputs/t0/{arm}';a=load_checkpoint(base/'complete.pt',p.spec);b=load_checkpoint(base/'canonical_T0.pt',p.spec)
 assert a.global_step==9050 and a.epoch==10;assert a.model_state_sha256==b.model_state_sha256
 norms=[m.eps for m in a.model.modules() if isinstance(m,torch.nn.LayerNorm)];assert len(norms)==25 and set(norms)=={1e-6}
 checks[arm]=dict(complete_sha256=sha(base/'complete.pt'),canonical_sha256=sha(base/'canonical_T0.pt'),model_sha256=a.model_state_sha256,encoder_sha256=model_state_sha256({k:t for k,t in a.model.state_dict().items() if not k.startswith('head.')}),epoch=a.epoch,global_step=a.global_step,layer_norm_count=len(norms),epsilon=1e-6)
 del a,b
index=[];lookup={};manifests={};summary={};identities={};samepixel={};file_hashes={}
for stage in STAGES:
 for split in ['train','dev']:
  ds=v.train_datasets(stage) if split=='train' else {s:l.dataset for s,l in v.dev_loaders(stage).items()}
  for source,d in ds.items():
   ys=[];ms=[];ix=[];ids=[];patientset=set();sampleset=set()
   for row in d.rows:
    key=digest([source,row.sample_key,row.dicom_id,row.reconstruction_id,row.processed_checksum])
    pix=(source,row.processed_path)
    assert pix not in samepixel or samepixel[pix]==key,'same pixels with inconsistent identity'
    samepixel[pix]=key
    if key not in lookup:
     lookup[key]=len(index);r=asdict(row);r.pop('observations');r.pop('supervision_bits');r.pop('stage_id')
     index.append(dict(index=len(index),key=key,source=source,first_stage=stage,first_split=split,root=str(d.root),row=r))
    enc=(encode_sample_labels if split=='train' else encode_evaluation_labels)(p.spec,d.stage,d.source,row.observations)
    if split=='train':d._check_mask_agreement(row,enc.valid_label_mask)
    ix.append(lookup[key]);ys.append(enc.target.numpy());ms.append(enc.valid_label_mask.numpy());ids.append(dict(index=lookup[key],row_fingerprint=row_fingerprint(row),patient=row.patient_id,sample=row.sample_key,image=row.dicom_id,reconstruction=row.reconstruction_id,stage=stage,split=split))
    patientset.add(row.patient_id);sampleset.add(row.sample_key)
   assert len(sampleset)==len(d.rows)
   y=np.stack(ys);m=np.stack(ms);idx=np.array(ix,dtype=np.int64);path=label_path(stage,source,split);npwrite(path,idx=idx,y=y,mask=m)
   private=R/f'outputs/identities/{stage}_{source}_{split}.json';write(private,ids)
   name=f'{"mimic" if source==SOURCES[0] else "ctrate"}_{stage.lower()}_{split}'
   manifests[name]=sha(pathlib.Path(p.data['manifest_dir'])/(name+'.parquet'))
   summary[name]=dict(rows=len(idx),positive=(y*m).sum(0).astype(int).tolist(),negative=((1-y)*m).sum(0).astype(int).tolist(),mask_sha256=arrhash(m),labels_sha256=sha(path),identity_sha256=sha(private))
   identities[(source,stage,split)]=(patientset,sampleset,set(ix))
   file_hashes[str(path.relative_to(R))]=sha(path)
   print(name,len(idx),flush=True)
leak={}
for source in SOURCES:
 train=[identities[(source,s,'train')] for s in STAGES];dev=[identities[(source,s,'dev')] for s in STAGES]
 for j,level in enumerate(['patient','sample','feature']):
  a=set.union(*(t[j] for t in train));b=set.union(*(t[j] for t in dev));assert not a&b
  overlap=sum(len(train[x][j]&train[y][j]) for x in range(4) for y in range(x+1,4));assert overlap==0
  leak[source+'_'+level]=dict(train_dev_overlap=0,between_training_stages=overlap)
write(R/'outputs/input_index.json',index)
intro={s:list(p.spec.introduced_class_indices(s)) for s in STAGES}
freeze=dict(schema_version=1,utc=utc(),seed=2027,settings=['S-B','D-B','S-R','D-R','S-S','D-S'],checkpoints=checks,protocol_sha256=sha(p.protocol_path),manifests=manifests,introduced=intro,shared=SHARED,classes=list(p.spec.global_classes),feature=dict(definition='original forward_features CLS head input',dimension=768,dtype='float32',eval=True,grad=False,amp=False,tf32=False,normalization='none; original deterministic loader unchanged',preprocessing_id=p.data['preprocessing_id'],input_index_sha256=sha(R/'outputs/input_index.json'),batch_size={'native_2d_train':32,'native_2d_dev':8,'native_3d':8}),labels=file_hashes,source_hashes={str(f.relative_to(R)):sha(f) for f in sorted((R/'code/src').rglob('*.py'))},mask='introduced-only train; cumulative legal evaluation; stage-specific labels separate from features',objective='a_isc=0.5*m_isc/M_s; q_c=sum a; mean objective divided by q_c; penalty lambda*||w||^2; bias unpenalized; per-class masked Gram; S uses q_sc',lambda_grid=[1e-4,1e-2,1.0],selection='T0 disease-macro AP, ties abs<=1e-6 by AUROC then larger lambda; S inherits R',bce=dict(dtype='float64',initialization='zero',optimizer='full-batch L-BFGS strong_wolfe',max_iterations=300,optional_additional_iterations=300,grad_inf_tolerance=1e-5,history_size=100,degenerate_single_label='unaccepted no finite bias optimum'),ridge=dict(dtype='float64',solver='Cholesky, no inverse or jitter',bias_regularized=False,residual_relative_tolerance=1e-8),acceptance=dict(logit_atol=1e-5,logit_rtol=1e-4,ridge_new12_gain_pp=.5,ridge_noninferiority_pp=-.3,ridge_full_cost_reduction=.5,ridge_final18_floor_pp=-.3,ridge_cxr5_auc_floor_pp=-.5,source_new3_cxr_auc_gain_pp=1,source_positive_diseases=2,source_new3_ct_auc_floor_pp=-.5,source_final18_floor_pp=-.3),new_dev_read_before_freeze=False,gpu_policy='User latest explicitly permits sharing any of eight healthy GPUs with sufficient free VRAM; max two feature workers, one per encoder; no DDP',history_deviation='scratch GPU6; DINO first7epochs GPU6 then epoch7/6335 full-state recovery to GPU3. Failure-time GPU labels not saved; cause unproven.',stopping='No extensions/second seed/strong baseline/DRR/backbone updates/test')
write(R/'freeze.json',freeze);write(R/'freeze.sha256.json',{'sha256':sha(R/'freeze.json')})
counts={s:{sp:sum(x['source']==s and x['first_split']==sp for x in index) for sp in ['train','dev']} for s in SOURCES}
write(R/'evidence/manifest_audit.json',dict(counts=counts,total_unique=len(index),expected_feature_bytes=len(index)*768*4,stages=summary,leakage=leak,metadata_seconds=time.monotonic()-start))
write(R/'audit.json',dict(utc=utc(),host=platform.node(),interpreter=sys.executable,torch=torch.__version__,numpy=np.__version__,pandas=pd.__version__,actual_import=__import__('remcil').__file__,freeze_sha256=sha(R/'freeze.json'),preparation=str(P),source_commit='edacd24e67434a383e7c458d9ea2dc8b0b0bde32',no_dependencies_added=True))
write(R/'completion.json',dict(status='PREPARED',utc=utc(),feature_encoders=0,logical_settings_completed=0))
print('FREEZE_SAVED',len(index),counts,flush=True)
