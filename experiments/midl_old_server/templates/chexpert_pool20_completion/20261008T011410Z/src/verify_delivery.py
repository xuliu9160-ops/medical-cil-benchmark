"""Independent final selected-pair arithmetic and cache identity checks; no resampling."""
import csv,statistics
import numpy as np
from locations import *
def main():
 result=read(R/'outputs/results.json');order=read(E/'private/input_order.json');studies=sorted([s for s in read(E/'private/studies.json') if s['eligible']],key=lambda s:s['study']);classes=read(R/'evaluation_plan.json')['classes'];slots={s['slot_id']:s for s in read(R/'private/model_slots.json')};cache={};refs={s['slot_id']:s for s in read(E/'private/model_slots.json')};details=[]
 def probabilities(key,seed,stage):
  sid=f'{key}:{seed}:{stage}'
  if sid in slots:rec=read(R/'queue'/(sid.replace(':','_')+'.json'));path=rec['prediction_path'];h=rec['prediction_sha256']
  else:
   rec=read(E/'queue/slots'/(sid.replace(':','_')+'.json'));path=str(E/f'private/predictions/{rec["task_id"]}.npy');h=rec['prediction_sha256']
  assert sha(path)==h
  if path not in cache:
   a=np.load(path,allow_pickle=False);cache[path]=np.array([a[[i for i,s in enumerate(order['studies']) if s==q['study']]].max(axis=0) for q in studies])
  return cache[path]
 def ap(y,p):
  ix=np.argsort(-p,kind='stable');y=y[ix];p=p[ix];tp=np.cumsum(y);cut=np.r_[np.flatnonzero(p[1:]!=p[:-1]),len(p)-1];cum=tp[cut];return float(np.sum(np.diff(np.r_[0,cum])*cum/(cut+1))/y.sum())
 def auc(y,p):
  d=p[y==1,None]-p[y==0][None,:];return float(np.mean((d>0)+.5*(d==0)))
 frozen={(q['seed'],q['criterion']):q for q in read(R/'selection_mapping.json')['selections']};independent={}
 for row in result['primary_selections']:
  assert row['key']==frozen[row['seed'],row['criterion']]['key'];p=probabilities(row['key'],row['seed'],'T3');aps=[];loss=[]
  for j,c in enumerate(classes):
   m=np.array([s['mask'][j] for s in studies],bool);y=np.array([s['targets'][j] for s in studies])[m];aps.append(ap(y,p[m,c['global_class_id']]))
   if c['global_class_id'] in [1,10]:
    p0=probabilities(row['key'],row['seed'],c['first_legal_stage']);loss.append(auc(y,p0[m,c['global_class_id']])-auc(y,p[m,c['global_class_id']]))
  macro=statistics.mean(aps);worst=max(loss);assert abs(macro-row['CXR_five_class_macro_AP'])<1e-12 and abs(worst-row['CXR_two_disease_worst_AUROC_loss'])<1e-12;independent[row['seed'],row['criterion']]=(macro,worst);details.append({'seed':row['seed'],'criterion':row['criterion'],'key':row['key'],'independent_classwise_rank_macro_AP':macro,'independent_pairwise_worst_AUROC_loss':worst,'selection_binding':'PASS'})
 for row in result['selection_cost']:
  a=independent[row['seed'],'max_mAP'];b=independent[row['seed'],'constrained'];assert abs(a[0]-b[0]-row['capability_cost'])<1e-12 and abs(a[1]-b[1]-row['CXR_retention_benefit'])<1e-12
 for s in slots.values():assert stat(s['checkpoint'])==s['checkpoint_stat']
 for n in ['paired_contrasts.csv','contrast_three_seed.csv','selection_cost.csv','selection_cost_three_seed.csv']:assert sha(E/'outputs'/n)==sha(R/'outputs'/('inherited_E_'+n))
 write('evidence/final_independent_acceptance.json',{'status':'PASS','utc':utc(),'selection_bindings':6,'macro_AP_independent_rank_recalculations':6,'worst_loss_independent_pairwise_recalculations':6,'cost_benefit_point_pairs':3,'all_new_checkpoint_stat_stable':12,'E_inherited_tables_byte_identical':4,'details':details,'new_forward_calls':0,'bootstrap_repeated':False})
 print('INDEPENDENT_FINAL_PASS',flush=True)
if __name__=='__main__':main()
