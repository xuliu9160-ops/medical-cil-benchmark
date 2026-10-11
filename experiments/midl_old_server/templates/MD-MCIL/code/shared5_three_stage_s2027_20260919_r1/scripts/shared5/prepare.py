"""CPU-only metadata compilation. Never loads image caches or historical weights."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import copy,hashlib,json,math,subprocess,sys
import pandas as pd
from common import *
from remcil.protocol import ProtocolSpec
from remcil.training.runner import RunPlan
from remcil.references.joint_data import joint_datasets,JointStream
from remcil.training.provenance import environment

def main():
 parent=ROOT/'data/benchmark_v0.1.1/protocol.json';original=read(parent)
 assert [len(s['introduced_classes']) for s in original['stages']]==[6,6,6]
 assert [original['global_classes'][i] for i in IDS]==CLASSES
 spec=copy.deepcopy(original);spec.update(protocol_id='md_mcil_shared5_three_stage',protocol_version='1.0.0',global_classes=CLASSES)
 for t,s in enumerate(spec['stages']):
  s['introduced_classes']=[c for c,i in zip(CLASSES,INTRO) if i==t]
  s['supervised_classes_by_source']={g:list(s['introduced_classes']) for g in SOURCES}
 counts=[];support=[];fingerprints={};patients={g:{} for g in SOURCES};binding={}
 for name,digest in original['data_binding']['manifest_sha256'].items():
  path=parent.parent/'manifests'/f'{name}.parquet';assert sha(path)==digest
  frame=pd.read_parquet(path);old=frame.copy(deep=True)
  for col in ['global_target_vector','source_valid_label_mask','train_supervision_mask']:
   frame[col]=frame[col].map(lambda x:''.join(str(x)[i] for i in IDS))
  # Preserve every other column, every row and original exclusion rule.
  dest=SUITE/'data/manifests'/path.name;frame.to_parquet(dest,index=False);binding[name]=sha(dest)
  included=frame.loc[frame.exclusion_reason==''];before=old.loc[old.exclusion_reason=='']
  g='native_2d' if name.startswith('mimic') else 'native_3d'
  split='train' if name.endswith('_train') else 'dev' if name.endswith('_dev') else 'test'
  if name!='mimic_expert_test':patients[g].setdefault(split,set()).update(included.patient_id.astype(str))
  empty=sum('1' not in m for m in included.train_supervision_mask)
  if split=='train':assert empty==0, f'{name}: {empty} empty rows need explicit adaptation before freeze'
  counts.append(dict(manifest=name,source=g,split=split,original_rows=len(old),included_images=len(included),patients=included.patient_id.nunique(),empty_current_supervision=empty,removed_by_shared5=0,added_by_shared5=0))
  for i,c in enumerate(CLASSES):
   y=included.global_target_vector.str[i];v=included.source_valid_label_mask.str[i]=='1';m=included.train_supervision_mask.str[i]=='1'
   support.append(dict(manifest=name,source=g,split=split,class_name=c,global_concept_id=IDS[i],head_index=i,valid_positive=int(((y=='1')&v).sum()),valid_negative=int(((y=='0')&v).sum()),missing=int((~v).sum()),current_positive=int(((y=='1')&m).sum()),current_negative=int(((y=='0')&m).sum()),current_masked=int((~m).sum())))
   if split=='train' and name.endswith(f't{INTRO[i]}_train'):assert ((y=='1')&m).any() and ((y=='0')&m).any(),(name,c)
  stable=['patient_id','study_id','scan_id','dicom_id','reconstruction_id','raw_path','processed_path','processed_checksum','exclusion_reason']
  assert before[stable].equals(included[stable])
  fingerprints[name]={'parent_sha256':digest,'projected_sha256':binding[name],'same_order_rows_pixels':True,'identity_sha256':hashlib.sha256(included[stable].to_json(orient='records').encode()).hexdigest()}
 for g,splits in patients.items():
  for a,b in [('train','dev'),('train','test'),('dev','test')]:assert not(splits[a]&splits[b]),(g,a,b)
 spec['data_binding']['manifest_sha256']=binding
 write(SUITE/'data/protocol.json',spec);p=ProtocolSpec.from_json(SUITE/'data/protocol.json');assert [p.cumulative_head_size(s) for s in p.stage_names]==[2,4,5]
 write(SUITE/'data/label_mapping.json',[dict(head_index=i,parent_global_concept_id=old,class_name=c,introduced_stage=f'T{INTRO[i]}') for i,(old,c) in enumerate(zip(IDS,CLASSES))])
 pd.DataFrame(counts).to_csv(SUITE/'evidence/cohort_counts.csv',index=False);pd.DataFrame(support).to_csv(SUITE/'evidence/label_support.csv',index=False)
 write(SUITE/'evidence/data_fingerprints.json',fingerprints)
 base=read(ROOT/'experiments/formal/release_v0.1.1_seed2027_r3/plan.json');base['protocol']=str(SUITE/'data/protocol.json');base['data']['manifest_dir']=str(SUITE/'data/manifests');base['run']['output_dir']=str(SUITE/'runs')
 for method in ['shared_t0','vanilla','lwf','mas']:
  plan=copy.deepcopy(base);plan['run']['run_id']=runroot(method).name;plan['run']['release_freeze']=str(SUITE/'configs'/f'{method}_freeze.json')
  if method!='shared_t0':plan['run']['t0_import']=str(SUITE/'configs/t0_import.json')
  write(SUITE/'configs'/f'{method}_plan.json',plan)
 write(SUITE/'configs/shared_t0_method.json',{'schema_version':1,'method':'shared_t0','method_hyperparameters':{'methods':{m:method_config(m) for m in ['vanilla','lwf','mas']}}})
 write(SUITE/'configs/t0_import.json',{'compatibility':'VERIFIED','source_plan':str(SUITE/'configs/shared_t0_plan.json'),'resume':str(runroot('shared_t0')/'checkpoints/complete_T0.pt'),'canonical':str(runroot('shared_t0')/'checkpoints/canonical_T0.pt'),'evidence':str(SUITE/'evidence/data_fingerprints.json')})
 # Metadata-only union; does not invoke assert_formal_ready or decode any image.
 plan=RunPlan.from_json(SUITE/'configs/shared_t0_plan.json');provider,ds=joint_datasets(plan)
 for g,d in ds.items():
  (SUITE/'data'/f'{g}_joint.jsonl').write_bytes(d.encoded_bytes())
 write(SUITE/'evidence/joint_support.json',{g:d.support() for g,d in ds.items()})
 old_joint=read(reference('joint')/'resolved_config.json');j=copy.deepcopy(old_joint)
 j.update(run_id=runroot('joint').name,run_root=str(runroot('joint')),freeze=str(SUITE/'configs/joint_freeze.json'),original_plan=str(SUITE/'configs/shared_t0_plan.json'),original_suite=str(SUITE/'suite.json'),matched_steps=27150,max_steps=27150,gpu=None,allowed_gpus=['0','1'],initialization='public scratch seed=2027; full five-row head; shared body and initial rows identical to CIL',union_manifest_sha256={g:d.manifest_sha256 for g,d in ds.items()})
 j['extension']={'enabled':False,'trigger_dev_map_gain':1e9,'patience':0,'min_improvement':0};j['checkpoint_selection']={'matched':'fixed update 27150; no extension'}
 write(SUITE/'configs/joint.json',j)
 budget=[]
 for method in ['vanilla','lwf','mas']:
  manifest=read(reference(method)/'run_manifest.json')
  for s in manifest['stages']:
   assert s['optimizer_steps']==9050 and s['epochs']==10
   budget.append({'method':method,'stage':s['stage'],'updates':s['optimizer_steps'],'run_id':reference(method).name,'report_hash':sha(reference(method)/'run_manifest.json')})
 pd.DataFrame(budget).to_csv(SUITE/'evidence/historical_budgets.csv',index=False)
 write(SUITE/'suite.json',{'id':NAME,'display_name':'Shared labels only (5 labels, 3 stages)','seed':2027,'methods':['vanilla','lwf','mas','joint'],'parent_protocol':str(parent),'parent_file_sha256':sha(parent),'protocol_sha256':p.protocol_sha256,'stage_updates':[9050]*3,'joint_updates':27150,'references':{m:str(reference(m)) for m in ['vanilla','lwf','mas','joint']},'closure_dependencies':DEPS,'joint_expected_exposures':JointStream(p,ds,plan.config.batch_size,2027).exposure(0,27150)})
 write(SUITE/'environment.json',environment());write(SUITE/'evidence/metadata_checks.json',{'status':'PASS','patient_isolation':True,'all_current_label_source_cells_have_positive_negative':True,'empty_train_rows':0,'no_new_filtering':True,'image_files_read':0,'gpu_used':False})
 print(json.dumps({'protocol_sha256':p.protocol_sha256,'counts':counts},indent=2))
if __name__=='__main__':main()
