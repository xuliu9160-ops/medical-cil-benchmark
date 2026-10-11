from common import *
os.environ['CUDA_VISIBLE_DEVICES']=''
import torch,gc,traceback
from remcil.training.checkpoint import load_checkpoint
from remcil.methods.mas import MAS,MASConfig
torch.set_num_threads(2)
def main():
 root=P0/'experiments/formal/formal_v020_4stage_s2027_20260912_r1_mas';p=plan('D_s2027_T0');checks=[]
 provenance=read(root/'provenance.json');assert provenance['git']['commit']=='edacd24e67434a383e7c458d9ea2dc8b0b0bde32' and provenance['method']=='mas' and provenance['method_hyperparameters']=={'lambda_mas':1.}
 assert read(root/'status.json')['status']=='COMPLETED'
 try:
  for st in STAGES:
   path=root/f'checkpoints/complete_{st}.pt';q=load_checkpoint(path,p.spec);assert q.current_stage==st and q.epoch==10 and q.global_step==(9050 if st=='T0' else 6040) and q.consolidation_complete and q.method_name=='mas'
   if st=='T0':assert sha(path)=='92e0fe465a4019919533c3dcb86cacb732c2ad0016af2153971facf6945f7188'
   method=MAS(MASConfig(1));method.load_state_dict(q.method_state);assert method.state.stages==tuple(STAGES[:STAGES.index(st)+1]);assert method.state.latest.anchor.model_state_sha256==q.model_state_sha256
   checks.append(dict(stage=st,complete_path=str(path),file_sha256=sha(path),model_tensor_hash=q.model_state_sha256,method_state_ref=q.method_state_ref,updates=q.global_step,epoch=q.epoch,consolidation_complete=q.consolidation_complete,dev_metrics=str(root/f'metrics/dev_{st}_per_class.json'),test_metrics_available=(root/f'metrics/test_{st}_per_class.json').is_file(),test_performance_read=False))
   del q,method;gc.collect()
  result=dict(status='VERIFIED_HISTORICAL_REFERENCE',seed=2027,lambda_mas=1,initialization='scratch',source_root=str(root),new_training_updates=0,not_added_to_main_candidate_pool=True,not_three_seed_reference=True,provenance=provenance,stages=checks)
 except Exception as e:result=dict(status='REFERENCE_ASSET_GAP',source_root=str(root),error=repr(e),traceback=traceback.format_exc(),verified_stages=checks,main_experiments_unaffected=True)
 write(N/'evidence/historical_scratch_reference.json',result)
 print(result['status'],flush=True)
if __name__=='__main__':main()
