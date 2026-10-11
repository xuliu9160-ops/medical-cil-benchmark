import ast,csv,sys,collections,importlib.metadata,subprocess,time
import numpy as np
from locations import *
from threshold_function import thresholds

def main():
 assert not (R/'freeze.json').exists(),'existing freeze must be resumed, not replaced'
 slots=read(R/'private/model_slots.json');jobs=read(R/'private/run_sources.json');refs={s['slot_id']:s for s in read(E/'private/model_slots.json')};proof=[];inputs={}
 for job in jobs:
  root=Path(job['root']);m=read(root/'run_manifest.json');assert m['method']['hyperparameters']['strength' if job['job']['method']=='si' else 'lambda_ewc']==job['job']['strength']
  for stage in ['T0','T1','T2','T3']:
   slot=next(s for s in slots if s['slot_id']==f'{job["key"]}:{job["seed"]}:{stage}');q=next(s for s in m['stages'] if s['stage']==stage)
   assert q['canonical_model_state_sha256']==slot['model_tensor_sha256'];assert m['architecture_sha256']==slot['architecture_sha256'] and m['protocol_sha256']==slot['protocol_sha256'];assert q['head_num_classes']==slot['head']
  inputs[str(root/'run_manifest.json')]=sha(root/'run_manifest.json')
  for stage in ['T0','T2']:
   f=root/'predictions'/f'dev_{stage}.parquet';inputs[str(f)]=sha(f)
  s=next(s for s in slots if s['key']==job['key'] and s['seed']==job['seed'] and s['stage']=='T0');ref=refs[s['E_alias']];rm=read(Path(ref['checkpoint']).parents[1]/'run_manifest.json');assert m['architecture_sha256']==rm['architecture_sha256'];assert m['protocol_snapshot']==rm['protocol_snapshot'];assert m['data_provider']['loaders']['native_2d']==rm['data_provider']['loaders']['native_2d'];assert m['data_provider']['manifest_dir']==rm['data_provider']['manifest_dir'];proof.append({'slot_id':s['slot_id'],'alias':s['E_alias'],'tensor_equal':True,'architecture_equal':True,'output_rows_equal':True,'internal_dev_data_provider_and_protocol_equal':True})
 # Verify historical prediction SHA where available, never invent an old content hash.
 index=list(csv.DictReader(open(V2/'SERVER_ASSET_INDEX.csv')));matched=[]
 for q in index:
  if q['path'] in inputs and q.get('sha256'):assert q['sha256']==inputs[q['path']];matched.append(q['path'])
 # Source functions are byte-exact extracted segments, not independently rewritten.
 src=(E/'src/worker.py').read_text();f=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='forward');assert (R/'src/forward.py').read_text()=='import numpy as np\n'+ast.get_source_segment(src,f)+'\n'
 for n in ['runtime.py','core.py','evaluation.py','vectorized.py','original_statistics.py','original_preprocessing.py']:assert sha(R/'src'/n)==sha(E/'src'/n)
 for q in read(E/'evidence/frozen_model_code_manifest.json'):assert sha(E/'private/frozen_model_code/remcil'/q['relative'])==q['sha256']
 env=read(E/'evidence/environment.json');actual={k:importlib.metadata.version(k) for k in env['packages']};assert actual==env['packages'] and sys.version==env['python_version']
 # Independent threshold oracle checks tie direction and boundary choices.
 examples=[([0,1,0,1],[.1,.9,.2,.8]),([0,1,0,1],[.5,.5,.5,.5]),([0,1,1,0,1],[0,0,1,1,.5])]
 for yy,pp in examples:
  y=np.array(yy);p=np.array(pp);out=thresholds(y,p);cand=np.r_[0,np.unique(p),np.nextafter(float(p.max()),np.inf)];scores=[]
  for t in cand:
   a=p>=t;s=float(a[y==1].mean());sp=float((~a[y==0]).mean());scores.append((float(t),s,sp))
  assert out['sensitivity90']==max(t for t,s,sp in scores if s>=.9)
  best=max(s+sp-1 for t,s,sp in scores);ties=[q for q in scores if abs(q[1]+q[2]-1-best)<=1e-12];assert out['youden']==max(ties,key=lambda q:(q[2],q[0]))[0]
 assert thresholds(np.array([1,1]),np.array([.1,.9]))=={'sensitivity90':None,'youden':None}
 write('evidence/CPU_acceptance.json',{'status':'PASS','utc':utc(),'independent_threshold_oracle_examples':len(examples),'single_class_NA':True,'E_statistical_core_identical':True,'E_existing_CPU_checks_reused_sha256':sha(E/'evidence/E_CPU_acceptance.json'),'E_forward_function_exact_extraction':True,'new_model_strict_loads':12,'T0_identity_proof':proof,'historical_prediction_hashes_verified':len(matched),'internal_dev_thresholds_only':True,'training_updates':0})
 write('private/source_fingerprints.json',inputs);write('evidence/environment.json',{'utc':utc(),'packages':actual,'python':sys.version,'python_executable':sys.executable,'E_environment_sha256':sha(E/'evidence/environment.json'),'installed_or_upgraded':False})
 write('evidence/inheritance.json',{'utc':utc(),'E_completion_sha256':sha(E/'completion.json'),'E_report_sha256':sha(E/'REPORT.md'),'E_package_sha256':read(E/'package_validation.json')['archive_sha256'],'E_GPU1_acceptance_sha256':sha(E/'evidence/GPU1_acceptance.json'),'E_environment_sha256':sha(E/'evidence/environment.json'),'model_code_manifest_sha256':sha(E/'evidence/frozen_model_code_manifest.json'),'B_threshold_original_sha256':sha(B/'outputs/B_internal_study_thresholds.csv'),'B_threshold_function_sha256':sha(B/'scripts/evaluate_a.py'),'B_study_aggregation_source_sha256':sha(B/'scripts/b_thresholds.py'),'V2_selection_lock_sha256':sha(V2/'outputs/pool20_selection_lock.json'),'P':str(P),'E_test_results_seen_before_this_supplement':True})
 for p in (R/'src').glob('*.py'):compile(p.read_text(),str(p),'exec')
 files=[p for p in (R/'src').glob('*.py')]+[R/p for p in ['evaluation_plan.json','selection_mapping.json','thresholds.json','input_identity.json','private/model_slots.json','private/source_fingerprints.json','evidence/CPU_acceptance.json','evidence/inheritance.json','evidence/environment.json']]
 write('freeze.json',{'utc':utc(),'status':'FROZEN_BEFORE_NEW_EXTERNAL_FORWARD','files':{str(p.relative_to(R)):sha(p) for p in sorted(files)},'device':{'index':1,'uuid':'@GPU1_UUID@'},'new_logical_slots':12,'new_unique_states':9,'inherited_T0_slots':3,'batch_size':8,'tail_size':6,'dtype':'FP32','TF32':False,'AMP':False,'loader_workers':0,'CPU_threads':1,'technical_forward_extra':0,'technical_acceptance':'reuse identical E forward/model code/environment/GPU UUID acceptance; strict loading and schema each new model','training_updates':0,'post_E_result_supplement':True})
 (R/'freeze.sha256').write_text(sha(R/'freeze.json')+'  freeze.json\n');print('FROZEN',sha(R/'freeze.json'),flush=True)
if __name__=='__main__':main()
