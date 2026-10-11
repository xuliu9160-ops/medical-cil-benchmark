from gcommon import *
import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score
original={(r['key'],int(r['seed']),r['stage'],r['class_name']):r for r in read(R/'private/cxr_reuse/original_metrics.json')};slots={s['slot_id']:s for s in read(R/'private/model_identity.verified.json')};classes=read(R/'private/cxr_reuse/original_plan.json')['classes'];studies=read(R/'private/cxr_reuse/studies.json');checks=0
for item in read(R/'private/cxr_reuse/manifest.json'):
 s=slots[item['slot_id']];p=R/item['R_prediction'];assert sha(p)==item['sha256'];a=np.load(p,allow_pickle=False)
 for j,c in enumerate(classes):
  cid=c['global_class_id']
  if cid not in s['seen_class_indices']:continue
  m=np.array([q['mask'][j] for q in studies],bool);y=np.array([q['targets'][j] for q in studies])[m];q=original[s['key'],s['seed'],s['stage'],c['name']]
  for met,v in [('AP',average_precision_score(y,a[m,cid])),('AUROC',roc_auc_score(y,a[m,cid]))]:assert abs(float(q[met])-float(v))<1e-10
  checks+=1
write('evidence/gpu/CXR_preinference_metric_acceptance.json',{'status':'PASS','utc':utc(),'checked_stage_class_pairs':checks,'max_tolerance':1e-10,'new_CXR_forward_calls':0});print('CXR_REUSE_METRIC_PASS',checks,flush=True)
