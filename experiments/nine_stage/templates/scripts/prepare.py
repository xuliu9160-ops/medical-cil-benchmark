from common import *
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy,shutil,math,argparse,importlib.util
import pandas as pd,numpy as np,torch
from remcil.protocol import ProtocolSpec,ProtocolSpecError
from remcil.data.labels import encode_sample_labels
from remcil.data.synthetic import build_mixed_stage_loader,epoch_order_seed
from remcil.models.factory import build_initial_model
from remcil.training.checkpoint import model_state_sha256,state_sha256
from remcil.training.rng import capture_rng_state

def main():
 parser=argparse.ArgumentParser(description='Prepare the frozen nine-stage protocol')
 parser.add_argument('--input-mode',choices=['original','reconstructed'],default='original')
 parser.add_argument('--baseline-recipes',type=Path,help='Repository experiments/baselines/splits directory; required for reconstructed inputs')
 args=parser.parse_args()
 verifier=None
 if args.input_mode=='reconstructed':
  if args.baseline_recipes is None:parser.error('--baseline-recipes is required in reconstructed mode')
  module=importlib.util.spec_from_file_location('frozen_split_verifier',args.baseline_recipes.parent/'tools/rebuild_split.py')
  verifier=importlib.util.module_from_spec(module);module.loader.exec_module(verifier)
 assert not (N/'freeze.json').exists()
 op=N/'source_protocol.json'; inputs=Path(read(N/'paths.json')['INPUTS']);assert sha(op)=='874c69b337211cdd54fc3b64dc587b6d0a6f0339a416d1e682b8541225a8776a'
 orig=read(op);assert orig['global_classes']==NAMES
 proto=copy.deepcopy(orig);proto['protocol_id']='md_mcil_nine_stage_exploration_v1';proto['stages']=[];proto['data_binding']['manifest_sha256']={}
 maps=[]
 for si,st in enumerate(STAGES):
  ids=[2*si,2*si+1]
  proto['stages'].append(dict(name=st,introduced_classes=[NAMES[c] for c in ids],supervised_classes_by_source={s:[NAMES[c] for c in ids if s==SOURCES[1] or c in SHARED] for s in SOURCES}))
  for c in ids:maps.append(dict(disease=NAMES[c],original_id=c,head_row=c,introduced_stage=st,parent_stage=f'T{PARENTS[si]}',legal_sources='native_2d,native_3d' if c in SHARED else 'native_3d'))
 write(N/'protocols/mapping.json',dict(rows=maps,head_to_original=list(range(18)),original_to_head=list(range(18)),shared_ids=sorted(SHARED)))
 csvwrite(N/'protocols/mapping.csv',maps)
 frames={};inventory=[];audits=[];support=[];pools=[]
 for name,h in orig['data_binding']['manifest_sha256'].items():
  relative=Path('benchmark_v0.2.0/manifests')/f'{name}.parquet';src=inputs/relative
  if verifier:
   checked=verifier.verify_manifest(src,verifier.recipe_for_manifest(args.baseline_recipes,relative),expected_original_sha=h)
  else:
   assert sha(src)==h
   checked={'mode':'original','sha256':h}
  frames[name]=pd.read_parquet(src)
  inventory.append(dict(path=str(src),sha256=sha(src),original_sha256=h,bytes=src.stat().st_size,verification=checked))
 for prefix in ['mimic','ctrate']:
  source=SOURCES[0 if prefix=='mimic' else 1]
  # Evaluation is the union of included original dev cases, deduplicated by native image identity.
  ds=[frames[f'{prefix}_t{k}_dev'] for k in range(4)]
  ds=[d[d.exclusion_reason.fillna('').eq('')].copy() for d in ds]
  keys=['patient_id','study_id','dicom_id','scan_id','reconstruction_id']
  union=pd.concat(ds,ignore_index=True)
  invariant=[c for c in union if c not in ['stage_id','introduced_label_mask','train_supervision_mask','protocol_id']]
  for _,group in union.groupby(keys,dropna=False,sort=False):
   assert all(group[c].fillna('').astype(str).nunique()==1 for c in invariant),('inconsistent dev duplicate',prefix)
  fixed=union.drop_duplicates(keys,keep='first').copy()
  pools.append(dict(source=source,split='dev',input_rows=[len(x) for x in ds],unique_rows=len(fixed),unique_patients=fixed.patient_id.nunique(),identity_sha256=digest(fixed[keys].fillna('').astype(str).to_dict('records')),deduplicated=len(union)-len(fixed),selection='all included dev records; no label filtering'))
  for si,stage in enumerate(STAGES):
   for split in ['train','dev']:
    name=f'{prefix}_{stage.lower()}_{split}';parent=f'{prefix}_t{PARENTS[si]}_{split}'
    df=frames[parent] if split=='train' else fixed
    new=df.copy(deep=True);new['stage_id']=stage;new['protocol_id']=proto['protocol_id']
    new['introduced_label_mask']=''.join('1' if i//2==si else '0' for i in range(18))
    new['train_supervision_mask']=df.source_valid_label_mask.map(lambda v:''.join(v[i] if i//2==si and (source==SOURCES[1] or i in SHARED) else '0' for i in range(18)))
    new['parent_stage_id']=f'T{PARENTS[si]}' if split=='train' else 'fixed_dev_union'
    new['cumulative_evaluation_mask']=df.source_valid_label_mask.map(lambda v:''.join(v[i] if i<=2*si+1 and (source==SOURCES[1] or i in SHARED) else '0' for i in range(18)))
    unchanged=[c for c in df if c not in ['stage_id','protocol_id','introduced_label_mask','train_supervision_mask']]
    assert df[unchanged].equals(new[unchanged]);assert (df.global_target_vector==new.global_target_vector).all();assert (df.source_valid_label_mask==new.source_valid_label_mask).all()
    dst=N/f'protocols/manifests/{name}.parquet';dst.parent.mkdir(parents=True,exist_ok=True);new.to_parquet(dst,index=False)
    proto['data_binding']['manifest_sha256'][name]=sha(dst)
    inc=new[new.exclusion_reason.fillna('').eq('')];assert split!='train' or len(inc)==COUNTS[PARENTS[si]][SOURCES.index(source)]
    audits.append(dict(manifest=name,parent_manifest=parent if split=='train' else 'union_t0_t1_t2_t3_dev',original_sha256=orig['data_binding']['manifest_sha256'][parent] if split=='train' else digest([orig['data_binding']['manifest_sha256'][f'{prefix}_t{k}_dev'] for k in range(4)]),derived_sha256=sha(dst),rows=len(new),included=len(inc),patients=inc.patient_id.nunique(),all_unchanged_fields_equal=True,all_18_target_bits_equal=True,all_18_source_valid_bits_equal=True,identity_sha256=digest(inc[keys].fillna('').astype(str).to_dict('records'))))
    ys=np.array([[int(c) for c in v] for v in inc.global_target_vector]);ms=np.array([[c=='1' for c in v] for v in inc.source_valid_label_mask]);active=list(range(2*si,2*si+2))
    zero=sum(v=='0'*18 for v in inc.train_supervision_mask)
    for c in (active if split=='train' else range(2*si+2)):
     legal=source==SOURCES[1] or c in SHARED;valid=ms[:,c] if legal else np.zeros(len(inc),bool);pos=valid&(ys[:,c]==1);neg=valid&(ys[:,c]==0)
     support.append(dict(stage=stage,parent_stage=f'T{PARENTS[si]}',split=split,source=source,class_id=c,disease=NAMES[c],new_class=c in active,legal=legal,status='VALID' if legal else 'N/A',positive=int(pos.sum()) if legal else None,negative=int(neg.sum()) if legal else None,valid_samples=int(valid.sum()) if legal else None,valid_patients=inc.loc[valid,'patient_id'].nunique() if legal else None,all_zero_supervision_samples=zero,pool_samples=len(inc),pool_patients=inc.patient_id.nunique()))
     if legal:assert pos.any() and neg.any(),('SUPPORT_MISSING',stage,split,source,NAMES[c],int(pos.sum()),int(neg.sum()))
 for name in ['mimic_silver_test','mimic_expert_test','ctrate_test']:
  src=inputs/'benchmark_v0.2.0/manifests'/f'{name}.parquet';dst=N/'protocols/manifests'/src.name;shutil.copyfile(src,dst);proto['data_binding']['manifest_sha256'][name]=sha(dst)
 write(N/'protocol.json',proto);write(N/'protocols/protocol.json',proto)
 write(N/'evidence/manifest_fingerprints.json',inventory);csvwrite(N/'evidence/identity_audit.csv',audits);csvwrite(N/'evidence/support_train_dev.csv',support);write(N/'evidence/fixed_evaluation_pools.json',pools)
 spec=ProtocolSpec.from_dict(proto);assert spec.stage_names==tuple(STAGES)
 bad=copy.deepcopy(proto);bad['protocol_id']='ordinary_protocol_must_still_reject'
 try:ProtocolSpec.from_dict(bad);raise AssertionError('ordinary empty source accepted')
 except ProtocolSpecError:pass
 bad=copy.deepcopy(proto);bad['stages'][1]['supervised_classes_by_source']['native_3d']=[]
 try:ProtocolSpec.from_dict(bad);raise AssertionError('CT empty source accepted')
 except ProtocolSpecError:pass
 checks=[];missing=[];seen=set()
 pp=plan(OWNER);provider=pp.build_provider()
 for si,st in enumerate(STAGES):
  datasets=provider.train_datasets(st)
  loader=build_mixed_stage_loader(pp.spec,datasets,batch_size=pp.config.batch_size,shuffle=True,data_order_seed=epoch_order_seed(2027,0),drop_last=False)
  assert len(loader)==STEPS[si]
  for source,ds in datasets.items():
   assert len(ds)==COUNTS[PARENTS[si]][SOURCES.index(source)]
   for row in ds.rows:
    enc=encode_sample_labels(pp.spec,st,source,row.observations);ds._check_mask_agreement(row,enc.valid_label_mask)
    if row.processed_path not in seen:
     seen.add(row.processed_path)
     if not Path(row.processed_path).is_file():missing.append(row.processed_path)
   x=ds[0]['x'];assert tuple(x.shape)==((1,224,224) if source==SOURCES[0] else (1,112,112,112)) and torch.isfinite(x).all()
  checks.append(dict(stage=st,steps=len(loader),samples={s:len(d) for s,d in datasets.items()},CT_tail=COUNTS[PARENTS[si]][1]%8 or 8,CXR_full_batches=math.ceil(COUNTS[PARENTS[si]][0]/32)))
 write(N/'evidence/loader_cpu.json',dict(checks=checks,unique_cache_paths=len(seen),missing=missing));assert not missing
 import random
 random.seed(2027);np.random.seed(2027);torch.manual_seed(2027);model=build_initial_model(pp.config.model_config,2,2027,2027)
 init=N/'initialization';init.mkdir(exist_ok=True);torch.save({'model':model.state_dict(),'rng':capture_rng_state(),'seed':2027},init/'scratch_initial.pt')
 write(init/'identity.json',dict(file_sha256=sha(init/'scratch_initial.pt'),model_sha256=model_state_sha256(model.state_dict()),rng_sha256=state_sha256(capture_rng_state()),model_config=config(OWNER)['run']['model_config'],mode='scratch',head_size=2))
 write(N/'budget.json',dict(logical_updates_per_run=63390,logical_total=380340,shared_T0_updates=9050,SI_T0_updates=9050,T1_T8_per_run=54340,planned_new_updates=344140,max_updates_without_sharing=380340,CT_exposures_per_trajectory=506710,technical_updates_separate=True,omega_and_eval_separate=True))
 write(N/'analysis_plan.json',dict(seed=2027,bootstrap_seed=2026100901,bootstrap_replicates=10000,comparisons=['MAS025-MAS1','MAS4-MAS1','SI1000-MAS1'],fixed_cells=[{'class_id':c,'source':s,'tau':f'T{c//2}'} for c in [1,10] for s in SOURCES],worst_metric='Fws_CM_PE_T8',signed=True,test_gate='all six nine-stage dev trajectories + local preparation + comparison plan sealed and hashed',dev_selection={'best_ability':'max final disease-balanced mAP, tie by run_id','best_retention':'min signed Fws_CM_PE_T8, tie by run_id'},no_performance_pass=True,history='descriptive, not matched budget; evaluation population agreement must be audited',evaluation_cohorts=['original union dev','original mimic_silver_test','original ctrate_test'],expert_test='not part of original primary aggregation; copied immutable manifest, not evaluated'))
 write(N/'evidence/preparation.json',dict(status='PASS',utc=utc(),identity_checks=len(audits),support_cells=len(support),cache_files=len(seen),missing=0,stages=STAGES,test_performance_read=False))
 print('PREPARATION_PASS',flush=True)
if __name__=='__main__':main()
