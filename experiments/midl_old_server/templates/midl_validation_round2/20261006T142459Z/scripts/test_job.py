from c_runtime import *
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.evaluation.artifacts import save_predictions

def main():
 lease=gpu_lease();guard_writes();torch.set_num_threads(1);j=next(x for x in read(R/'configs/c_matrix.json') if x['name']==sys.argv[1]);gatepath=R/'outputs'/f"gate_{j['method']}.json";gate=read(gatepath);assert gate['family']==j['method'];assert sha(R/'outputs'/f"gate_{j['method']}_inputs.json")==gate['input_manifest_sha256'];root=R/'runs'/j['name'];write(root/'test_entry.json',{'opened_utc':utc(),'family_gate_sha256':sha(gatepath),'gpu_uuid':UUID,'historical_test_visible':True});cost=read(root/'test_cost.json') if (root/'test_cost.json').exists() else []
 for j in [j]:
  runner=Runner(j);history=[];root=R/'runs'/j['name']
  for stage in ['T0','T1','T2','T3']:
   complete=root/'metrics'/f'test_{stage}_summary.json'
   # Reuse only fully saved outputs; no training or method consolidation here.
   checkpoint=root/'checkpoints'/f'canonical_{stage}.pt'
   prior=next((x for x in cost if x['run_id']==j['name'] and x['stage']==stage),None)
   if prior and complete.exists() and (root/'predictions'/f'test_{stage}.parquet').exists():
    from remcil.evaluation.average_precision import PerClassAP
    from remcil.evaluation.aggregate import ClassAP
    details={(x['source'],x['class_id']):x for x in read(root/'metrics'/f'test_{stage}_per_class.json')};classes=[]
    for c in read(complete)['per_class']:
     parts=[]
     for source,v in c['per_source'].items():
      q=details[source,c['class_index']];assert v==q['AP'];parts.append((source,PerClassAP(c['class_index'],v,q['positive']+q['negative'],q['positive'],q['negative'],True,None)))
     classes.append(ClassAP(c['class_index'],c['average_precision'],tuple(parts),tuple(n for n,_ in parts)))
    history.append((stage,tuple(classes)));continue
   t=time.monotonic();loaded=load_checkpoint(checkpoint,runner.spec,expected_kind='canonical',expected_stage=stage);model=loaded.model.to('cuda:0');pred=collect_stage_predictions(model,runner.spec,runner.provider.eval_loaders(stage),stage);details=save_predictions(pred,runner.spec,root/'predictions'/f'test_{stage}.parquet','test');report=evaluate_stage(runner.spec,stage,pred,history=history);history.append(report.history_entry());write(root/'metrics'/f'test_{stage}_per_class.json',details);write(complete,report.to_dict());cost.append({'run_id':j['name'],'stage':stage,'seconds':time.monotonic()-t,'GPU_UUID':UUID,'precision':'float32','checkpoint_model_hash':loaded.model_state_sha256});write(root/'test_cost.json',cost);del loaded,model,pred;gc.collect();torch.cuda.empty_cache();print(j['name'],stage,'test complete',flush=True)
 assert len(cost)==4;write(root/'test_verification.json',{'status':'COMPLETE','candidate_stages':len(cost),'utc':utc(),'new_training_updates':0,'family_gate_sha256':sha(gatepath)})
if __name__=='__main__':main()
