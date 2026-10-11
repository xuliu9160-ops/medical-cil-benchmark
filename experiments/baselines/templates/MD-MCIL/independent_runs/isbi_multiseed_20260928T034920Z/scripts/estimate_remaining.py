"""Scheduling estimate only; no metrics, priorities or training configs changed."""
import json,csv,collections,datetime,statistics
from pathlib import Path
from runtime import B,R,read,write
Q=R/'independent_runs/coordination_20260919';q=read(Q/'state.json');jobs=read(B/'all_jobs.json');retry={r['original_job_id']:r['replacement_job_id'] for r in read(B/'queue/retries_r2.json')};now=datetime.datetime.now(datetime.timezone.utc)
def state(j):
 key='isbi_20260928T034920Z_'+j['run_id'];return q['jobs'][retry.get(key,key)]
# Same original-method full sequences, measured on the two bound cards.
a=next(j for j in jobs if j['run_id']=='isbi_four_U_agem_all_s2028');b=next(j for j in jobs if j['run_id']=='isbi_four_U_agem_all_s2029');ratio=state(a)['wall_seconds']/state(b)['wall_seconds']
# Natural T0 cost isolated by full vs adopted ER/DER++/A-GEM on GPU1.
t0_samples=[]
for m in ['er','derpp','agem']:
 pair=[next(j for j in jobs if j['run_id']==f'isbi_four_U_{m}_all_s{s}') for s in [2027,2029]]
 full=next(j for j in pair if not j.get('t0_source'));adopt=next(j for j in pair if j.get('t0_source'))
 t0_samples.append((state(full)['wall_seconds']-state(adopt)['wall_seconds'])/3600)
plain_t0=statistics.median(t0_samples)
observed_incremental={}
for j in jobs:
 if j['kind']=='cil' and j.get('family')=='four' and j['gpu']==1 and j.get('t0_source') and state(j)['status']=='COMPLETED':
  observed_incremental[j['method']]=state(j)['wall_seconds']/3600
rows=[]
for j in jobs:
 s=state(j)
 if s['status']=='COMPLETED':continue
 gpu=j['gpu'];scale=ratio if gpu==0 else 1.;root=B/'runs'/j['run_id'];reference=Path(j['reference_path']);rstatus=read(reference/'status.json');refenv=read(reference/'environment.json');refgpu=int(refenv.get('CUDA_VISIBLE_DEVICES',1));refscale=ratio if refgpu==0 else 1.
 method=j.get('method','vanilla');family=j.get('family','four');kind=j['kind']
 natural=kind=='t0' or (kind=='cil' and not j.get('t0_source'))
 t0cost=(plain_t0+(.4 if method in ['mas','ewc'] else 0))*scale
 if kind=='t0':
  hours=plain_t0*scale*(1.15 if j.get('capture_methods') else 1.0);basis='observed natural T0 delta; 15% capture allowance where applicable';incremental=0
 elif kind=='joint':
  hours=rstatus['wall_seconds']/3600/refscale*scale;incremental=hours;basis='same offline reference full wall, normalized by measured GPU ratio'
 else:
  reports=[read(p) for p in sorted((reference/'reports').glob('stage_T*.json'))];ref_t0=next(r for r in reports if r['stage']=='T0');trained=ref_t0.get('optimizer_steps_this_process',ref_t0.get('epochs_run',10)*ref_t0['steps_per_epoch'])>0
  ref_full=rstatus['wall_seconds']/3600/refscale
  incremental=max(0,ref_full-(plain_t0+(.4 if method in ['mas','ewc'] else 0) if trained else 0))
  if family=='four' and method in observed_incremental:incremental=observed_incremental[method];basis='same-method current-batch GPU1 incremental wall'
  else:basis='same protocol/method historical wall; adjust actual T0 adoption and measured GPU ratio'
  incremental*=scale;hours=incremental+(t0cost if natural else 0)
 if s['status']=='RUNNING':
  st=read(root/'status.json');stage=st.get('stage','T0');idx=int(stage[1:]);step=st.get('global_step',st.get('cursor',0));budget=j['expected_updates']
  if kind=='cil':
   remaining_incremental=sum(budget[max(idx,1):])-(step if idx>0 else 0);den=sum(budget[1:]);hours=incremental*max(0,remaining_incremental/den)+(t0cost*max(0,(budget[0]-step)/budget[0]) if idx==0 and natural else 0)
   # Keep time for final consolidation/evaluation/checkpoint at the active boundary.
   hours+=.15*scale
  else:hours=max(0,hours-(now.timestamp()-s['launched'])/3600)
 rows.append({'run_id':j['run_id'],'gpu':gpu,'priority':j['priority'],'status':s['status'],'estimated_remaining_hours':hours,'natural_T0_included':natural,'basis':basis,'reference_run':j['reference_path']})
totals={g:sum(r['estimated_remaining_hours'] for r in rows if r['gpu']==g) for g in [0,1]};priority={g:{f'through_P{p}':sum(r['estimated_remaining_hours'] for r in rows if r['gpu']==g and r['priority']<=p) for p in [1,2,3]} for g in [0,1]}
summary={'generated_utc':now.isoformat(),'measured_GPU0_to_GPU1_AGEM_full_wall_ratio':ratio,'plain_T0_GPU1_hours_median':plain_t0,'T0_delta_samples_hours':t0_samples,'GPU_remaining_hours_central':totals,'GPU_remaining_hours_planning_range':{g:[v*.8,v*1.25] for g,v in totals.items()},'priority_cumulative_hours':priority,'training_finish_utc_central':(now+datetime.timedelta(hours=max(totals.values()))).isoformat(),'assumptions':['same two fixed GPU lanes running continuously, no new competing jobs','no OOM, disk failure or T0 mismatch requiring intervention','25% high-side /20% low-side scheduling sensitivity, not a statistical confidence interval','includes historical training/evaluation/checkpoint/consolidation wall; final full-asset hashing/package time excluded and must be added'],'no_schedule_or_scientific_definition_change':True}
stamp=now.strftime('%Y%m%dT%H%M%SZ');folder=B/'evidence/eta';folder.mkdir(parents=True,exist_ok=True);write(folder/f'{stamp}.json',{'summary':summary,'jobs':rows})
with (folder/f'{stamp}.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
print(json.dumps(summary,indent=2));print('ESTIMATE_FILE',folder/f'{stamp}.json')
