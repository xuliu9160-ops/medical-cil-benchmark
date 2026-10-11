import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import sys,json,hashlib,subprocess,torch
from pathlib import Path
ROOT=Path('@WORKSPACE@/MD-MCIL');CODE=ROOT/'code/regularizer-mechanism-20260925';sys.path[:0]=[str(CODE/'src'),str(CODE/'scripts/regularizer_study')]
from common import *
from evaluate import measure
from remcil.training.checkpoint import model_state_sha256
references={'original_MAS':RUNS['mas'],'M0':ROOT/'independent_runs/mas_mechanism_20260919/runs/M0','M2':ROOT/'independent_runs/mas_mechanism_20260919/runs/M2','C0':ROOT/'independent_runs/mas_compact_source_20260922T153717Z/runs/C0','C2':ROOT/'independent_runs/mas_compact_source_20260922T153717Z/runs/C2','A1':ROOT/'independent_runs/mas_round3_20260923T201438Z/runs/A1','A2':ROOT/'independent_runs/mas_round3_20260923T201438Z/runs/A2'}
rows=[];select=[]
for label,root in references.items():
 d=torch.load(root/'checkpoints/complete_T0.pt',map_location='cpu',weights_only=False,mmap=True);actual=model_state_sha256(d['model_state_dict']);assert actual=='8067619e2e864c71b36765a72cdbf861c452d4a1741fd151dad718ea43c47c59'
 metrics=measure(root)[0];row=dict(label=label,root=str(root),T0_actual_sha256=actual,code=read(root/'provenance.json')['git'],protocol_sha256=d['protocol_sha256'],method=read(root/'resolved_config.json')['method'],hardware=read(root/'environment.json').get('CUDA_VISIBLE_DEVICES'),dev_metrics=metrics,eligible_strength_reference=label in ['original_MAS','C0','A1']);rows.append(row)
 if row['eligible_strength_reference']:select.append(row)
 print(label,metrics['final_AP'],flush=True)
selected=max(select,key=lambda x:x['dev_metrics']['final_AP'])
write(STUDY/'evidence/mas_reference.json',dict(status='PASS',references=rows,selected=selected['label'],selected_dev_metrics=selected['dev_metrics'],selection='highest existing ordinary-four-stage seed2027 final dev mAP among original MAS(lambda1), verified compact C0(lambda1), A1(C0 per-parameter lambda.25); M0/M2/C2/A2 only labeled historical mechanism context',probe_target='original MAS lambda1 fixed; reference selection does not alter probe rule'))
