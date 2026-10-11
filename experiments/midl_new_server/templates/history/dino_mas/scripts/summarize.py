"""Aggregate existing dev results only. Never trains or loads images."""
from common import *
import csv
OUT=N/'outputs/summary'
def table(name,rows):
 write(OUT/(name+'.json'),rows)
 if rows:
  p=OUT/(name+'.csv')
  with p.open('w') as f:
   w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def events(name):
 p=N/'outputs'/name;return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []
def main():
 assert read(N/'completion.json')['status']=='COMPLETE'
 p=plan();M={}
 for st in STAGES:
  M['D-MAS',st]=read(N/f'outputs/metrics/{st}.json');M['D-B',st]=read(R/f'outputs/heads/dino/{st}_B_metrics.json');M['D-BS',st]=read(S/f'outputs/metrics/{st}.json')
 settings=['D-MAS','D-B','D-BS'];full=[];stages=[];summary=[];ret=[];parts=[];groups=[]
 for method in settings:
  for st in STAGES:
   met=M[method,st];stages.append(dict(setting=method,stage=st,**met['macro']))
   for r in met['details']:full.append(dict(setting=method,stage=st,source=r['source'],class_id=r['class_id'],class_name=p.spec.global_classes[r['class_id']],AP=r['AP'],AUROC=r['AUROC'],positive=r['positive'],negative=r['negative'],AP_undefined_reason=r['AP_undefined_reason'],AUROC_undefined_reason=r.get('AUROC_undefined_reason', None if r['AUROC'] is not None else ('no valid labels' if r['positive']+r['negative']==0 else 'no positive labels' if r['positive']==0 else 'no negative labels'))))
  row=dict(setting=method)
  for k in ['AP','AUROC']:
   row['T0_'+k]=M[method,'T0']['macro'][k];row['new12_first_'+k]=mean([M[method,st]['per_disease'][k][c] for st in STAGES[1:] for c in p.spec.introduced_class_indices(st)]);row['final18_'+k]=M[method,'T3']['macro'][k]
  summary.append(row)
  for c in range(18):
   st=next(st for st in STAGES if c in p.spec.introduced_class_indices(st))
   for source in SOURCES:
    a=next(r for r in M[method,st]['details'] if (r['source'],r['class_id'])==(source,c));b=next(r for r in M[method,'T3']['details'] if (r['source'],r['class_id'])==(source,c));assert (a['positive'],a['negative'])==(b['positive'],b['negative'])
    for k in ['AP','AUROC']:ret.append(dict(setting=method,source=source,class_id=c,class_name=p.spec.global_classes[c],introduction=st,metric=k,positive=a['positive'],negative=a['negative'],first=a[k],final=b[k],retention_delta_pp=None if st=='T3' or a[k] is None else 100*(b[k]-a[k]),retention_window='NA' if st=='T3' else st+' to T3'))
  for source in SOURCES:
   for group,ids in {'shared5':SHARED,'T0_shared2':[0,1],'new_shared3':[6,10,14],'PE_Consolidation':[10,14],'CT_only13':[c for c in range(18) if c not in SHARED]}.items():
    dd=[x for x in M[method,'T3']['details'] if x['source']==source and x['class_id'] in ids]
    groups.append(dict(setting=method,source=source,group=group,AP=mean([x['AP'] for x in dd]),AUROC=mean([x['AUROC'] for x in dd]),positive_label_pairs=sum(x['positive'] for x in dd),negative_label_pairs=sum(x['negative'] for x in dd)))
 for method in ['D-B','D-BS']:
  for c in range(18):
   intro=next(st for st in STAGES if c in p.spec.introduced_class_indices(st))
   for k in ['AP','AUROC']:
    valid=[s for s in SOURCES if next(r for r in M[method,'T3']['details'] if r['source']==s and r['class_id']==c)[k] is not None]
    for source in valid:
     def get(m,st):return next(r for r in M[m,st]['details'] if (r['source'],r['class_id'])==(source,c))
     af,bf=get(method,intro),get('D-MAS',intro);al,bl=get(method,'T3'),get('D-MAS','T3')
     assert (af['positive'],af['negative'])==(bf['positive'],bf['negative'])==(al['positive'],al['negative'])==(bl['positive'],bl['negative'])
     first=af[k]-bf[k];keep=(al[k]-af[k])-(bl[k]-bf[k]);final=al[k]-bl[k];assert abs(first+keep-final)<1e-12
     parts.append(dict(comparison=method+' minus D-MAS',source=source,class_id=c,class_name=p.spec.global_classes[c],group='T0_six' if c<6 else 'new_twelve',introduction=intro,metric=k,positive=al['positive'],negative=al['negative'],first_difference_pp=100*first,retention_difference_pp=100*keep,final_difference_pp=100*final,retention_window='NA; algebra contribution 0' if intro=='T3' else intro+' to T3',weight=1/(18*len(valid)),first_contribution_pp=100*first/(18*len(valid)),retention_contribution_pp=100*keep/(18*len(valid)),final_contribution_pp=100*final/(18*len(valid))))
 agg=[]
 for method in ['D-B','D-BS']:
  for k in ['AP','AUROC']:
   for group in ['T0_six','new_twelve','all18']:
    rr=[r for r in parts if r['comparison']==method+' minus D-MAS' and r['metric']==k and (group=='all18' or r['group']==group)]
    agg.append(dict(comparison=method+' minus D-MAS',metric=k,group=group,first_contribution_pp=sum(r['first_contribution_pp'] for r in rr),retention_contribution_pp=sum(r['retention_contribution_pp'] for r in rr),final_contribution_pp=sum(r['final_contribution_pp'] for r in rr)))
 for name,rows in [('three_settings',summary),('stage_macros',stages),('all_class_source',full),('first_final_retention',ret),('shared_groups',groups),('first_retention_decomposition',parts),('decomposition_aggregates',agg),('final_shared5',[x for x in full if x['stage']=='T3' and x['class_id'] in SHARED])]:table(name,rows)
 omega={st:read(N/f'evidence/{st}_omega.json')['seconds'] for st in STAGES};epochs=events('epoch_costs.jsonl');save=events('checkpoint_costs.jsonl');ev=events('eval_costs.jsonl');proc=events('process_costs.jsonl')
 b=read(R/'outputs/summary/costs.json')['standalone']['dino_B'];bs=read(S/'outputs/summary/costs.json');t0=b['prior_T0_adaptation_seconds'];active=sum(x['seconds'] for x in proc)
 cost=dict(D_MAS=dict(new_actual_worker_seconds=active,T0_prior_seconds=t0,standalone_including_terminal_Omega_seconds=active+t0,through_T3_prediction_components_seconds=active-omega['T3'],standalone_without_terminal_Omega_seconds=active-omega['T3']+t0,terminal_T3_Omega_seconds=omega['T3'],Omega_by_stage_seconds=omega,epoch_training_and_boundary_save_seconds=sum(x['wall_seconds'] for x in epochs),checkpoint_cost_seconds_included_in_epochs_and_lifecycle=sum(x['seconds'] for x in save),dev_seconds=sum(x['seconds'] for x in ev),epoch_details=epochs,failures=events('failures.jsonl'),sessions=events('device_sessions.jsonl'),accounting='Do not sum overlapping epoch/checkpoint/component timings. Process totals cover recorded worker sessions. The earlier pretraining logger failure and CPU preparation failures were not fully timed and are separate, not silently counted as zero. Removing T3 Omega is a component counterfactual; GPU conditions differ from historical B/BS.'),D_B=b,D_BS=bs)
 write(OUT/'costs.json',cost)
 print(json.dumps(summary,indent=2))
if __name__=='__main__':main()
