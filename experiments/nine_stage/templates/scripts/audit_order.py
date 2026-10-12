"""CPU metadata-only traversal through the actual loader; no cache pixels or training."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from common import *
import torch
from remcil.data.synthetic import build_mixed_stage_loader,epoch_order_seed
from remcil.data.labels import encode_sample_labels
class LabelsOnly(torch.utils.data.Dataset):
 def __init__(self,ds):
  self.items=[];x=torch.zeros((1,1,1) if ds.source.name=='native_2d' else (1,1,1,1))
  for row in ds.rows:
   enc=encode_sample_labels(ds.spec,ds.stage,ds.source,row.observations)
   self.items.append(dict(x=x,target=enc.target,valid_label_mask=enc.valid_label_mask,sample_id=row.sample_key,patient_id=row.patient_id,study_id=row.study_id,source=ds.source.name,source_stage=ds.stage.name,split=ds.split))
 def __len__(self):return len(self.items)
 def __getitem__(self,i):return self.items[i]
def main():
 torch.set_num_threads(2);p=plan(OWNER);provider=p.build_provider();rows=[];checks=[]
 for si,st in enumerate(STAGES):
  datasets={s:LabelsOnly(d) for s,d in provider.train_datasets(st).items()}
  for e in range(10):
   loader=build_mixed_stage_loader(p.spec,datasets,batch_size=p.config.batch_size,shuffle=True,data_order_seed=epoch_order_seed(2027,e),drop_last=False)
   h={s:hashlib.sha256() for s in SOURCES};zero={s:0 for s in SOURCES};ex={s:0 for s in SOURCES};hist={s:{} for s in SOURCES};valid={s:0 for s in SOURCES};prefix=[]
   for step,b in enumerate(loader):
    if step<2:prefix.append([list(sb.provenance.sample_id) for _,sb in b])
    for s,sb in b:
     ids=list(sb.provenance.sample_id);h[s].update(json.dumps(ids,separators=(',',':')).encode());n=len(ids);ex[s]+=n;hist[s][str(n)]=hist[s].get(str(n),0)+1;nn=int(sb.valid_label_mask.sum());valid[s]+=nn;zero[s]+=int(nn==0)
   assert step+1==STEPS[si] and ex['native_3d']==COUNTS[PARENTS[si]][1]
   if si in CT_ONLY:assert zero['native_2d']==STEPS[si] and valid['native_2d']==0
   rows.append(dict(stage=st,epoch=e+1,updates=step+1,input_order_sha256={s:v.hexdigest() for s,v in h.items()},source_exposures=ex,batch_size_histogram=hist,all_zero_mask_batches=zero,effective_label_exposures=valid,first_two_batches_sha256=digest(prefix)))
  print('ORDER_AUDITED',st,flush=True)
 write(N/'evidence/expected_epoch_orders.json',dict(status='PASS',utc=utc(),rows=rows,metadata_only=True,real_loader=True,actual_pixels_read=False,formal_updates=0))
 assert sum(x['source_exposures']['native_3d'] for x in rows)==506710
 csvwrite(N/'evidence/expected_exposures.csv',[dict(stage=x['stage'],epoch=x['epoch'],source=s,exposures=x['source_exposures'][s],zero_mask_batches=x['all_zero_mask_batches'][s],valid_label_exposures=x['effective_label_exposures'][s],input_order_sha256=x['input_order_sha256'][s]) for x in rows for s in SOURCES])
if __name__=='__main__':main()
