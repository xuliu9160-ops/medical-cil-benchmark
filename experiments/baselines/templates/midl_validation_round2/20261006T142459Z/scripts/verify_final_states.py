from c_runtime import *
import time
start=time.monotonic();torch.set_num_threads(1);rows=[]
for j in read(R/'configs/c_matrix.json'):
 assert read(R/'runs'/j['name']/'verification.json')['new_formal_updates']==18120
 root=R/'runs'/j['name'];p=RunPlan.from_json(j['plan']);src=load_checkpoint(root/'checkpoints/complete_T3.pt',p.spec,expected_kind='resume',expected_stage='T3');m=method(j);m.load_state_dict(src.method_state);assert effective(m)==j['strength'];assert src.method_name==j['method'] and src.global_step==6040 and src.epoch==10 and src.consolidation_complete
 if j['method']=='lwf':assert src.method_state['stats']['old_class_count']==14 and src.method_state['stats']['teacher_stage']=='T2'
 r={'run':j['name'],'seed':j['seed'],'family':j['method'],'target_strength':j['strength'],'effective_after_final_state_load':effective(m),'model_sha256':src.model_state_sha256,'merged_method_state_sha256':state_sha256(src.method_state),'optimizer_present':bool(src.optimizer_state_dict),'RNG_present':bool(src.rng_state),'scheduler':src.scheduler_state,'completed_updates':src.global_step,'consolidation_complete':True};rows.append(r);del src,m;gc.collect()
write(R/'outputs/final_state_verification.json',{'status':'PASS','utc':utc(),'seconds':time.monotonic()-start,'rows':rows,'new_training_updates':0})
