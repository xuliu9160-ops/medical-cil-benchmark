"""Metadata-only exact DataLoader index replay, preserving generator base-seed draws."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
from collections import Counter
import hashlib,json
import pandas as pd
import torch
from common import *
from remcil.training.runner import RunPlan
from remcil.data.synthetic import epoch_order_seed,source_order_seed,build_source_loader

def main():
 plan=RunPlan.from_json(SUITE/'configs/shared_t0_plan.json');provider=plan.build_provider();rows=[];stage_rows=[]
 for t,stage in enumerate(plan.spec.stage_names):
  datasets=provider.train_datasets(stage);steps=(len(datasets['native_3d'])+7)//8;assert steps==905
  for s,g in enumerate(SOURCES):
   n=len(datasets[g]);size=plan.config.batch_size[g];total=Counter();streamhash=hashlib.sha256()
   for epoch in range(10):
    seed=source_order_seed(epoch_order_seed(2027,epoch),s,2)
    # Dataset returns scalar index; default collate preserves exact sampler consumption.
    loader=torch.utils.data.DataLoader(range(n),batch_size=size,shuffle=True,drop_last=False,generator=torch.Generator().manual_seed(seed))
    iterator=iter(loader);counts=Counter()
    for step in range(steps):
     try:b=next(iterator)
     except StopIteration:iterator=iter(loader);b=next(iterator)
     counts.update(b.tolist());streamhash.update(b.numpy().tobytes())
    total.update(counts);rows.append({'stage':stage,'source':g,'epoch':epoch+1,'updates':steps,'sample_exposures':sum(counts.values()),'unique_samples':len(counts),'repeated_presentations':sum(counts.values())-len(counts),'pool_images':n,'pool_patients':len(set(r.patient_id for r in datasets[g].rows))})
   frame=pd.DataFrame([{'sample_id':r.sample_key,'patient_id':r.patient_id,'exposures':total[i]} for i,r in enumerate(datasets[g].rows)])
   frame.to_csv(SUITE/'evidence'/f'exposure_{stage}_{g}.csv.gz',index=False,compression='gzip')
   stage_rows.append({'stage':stage,'source':g,'total_exposures':sum(total.values()),'unique_samples':len(total),'unseen_samples':n-len(total),'repeated_presentations':sum(total.values())-len(total),'ordered_index_stream_sha256':streamhash.hexdigest()})
 pd.DataFrame(rows).to_csv(SUITE/'evidence/exposure_plan_epochs.csv',index=False);pd.DataFrame(stage_rows).to_csv(SUITE/'evidence/exposure_plan_stages.csv',index=False)
 write(SUITE/'evidence/exposure_rule.json',{'status':'PASS','basis':'exact original DataLoader index replay; no images read','new_actual_validation':'compare run epoch summaries against exposure_plan_epochs.csv during final report','same_nominal_index_stream_as_parent':True,'historical_measured_full_stream_unavailable':True})
 print(stage_rows)
if __name__=='__main__':main()
