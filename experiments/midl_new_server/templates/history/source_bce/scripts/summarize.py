from common import *

def subset(m,source,ids,key):return mean([r[key] for r in m['details'] if r['source']==source and r['class_id'] in ids])
def main():
 start=time.monotonic();assert read(OUTPUT_ROOT/'completion.json')['status']=='COMPLETE'
 metrics_all={}
 for name,old in [('D-B','B'),('D-R','R'),('D-RS','S')]:
  for stage in STAGES:metrics_all[(name,stage)]=read(SOURCE_ROOT/f'outputs/heads/dino/{stage}_{old}_metrics.json')
 for stage in STAGES:metrics_all[('D-BS',stage)]=read(OUTPUT_ROOT/f'outputs/metrics/{stage}.json')
 methods=['D-B','D-BS','D-R','D-RS'];summary=[];stage_rows=[];full=[];groups=[];retention=[];contrasts=[]
 group_ids={'T0_shared_two':[0,1],'new_shared_three':[6,10,14],'Pleural_Effusion_and_Consolidation':[10,14],'all_shared_five':SHARED}
 for name in methods:
  final=metrics_all[(name,'T3')];t0=metrics_all[(name,'T0')]
  item=dict(setting=name,origin='new' if name=='D-BS' else 'prior_reused')
  for k in ['AP','AUROC']:
   item['T0_'+k]=t0['macro'][k];item['new12_first_'+k]=mean([metrics_all[(name,stage)]['per_disease'][k][c] for stage in STAGES[1:] for c in INTRO[stage]]);item['final18_'+k]=final['macro'][k]
  summary.append(item)
  for stage in STAGES:
   m=metrics_all[(name,stage)];stage_rows.append(dict(setting=name,stage=stage,AP=m['macro']['AP'],AUROC=m['macro']['AUROC']))
   for row in m['details']:full.append(dict(setting=name,stage=stage,**row))
   for c in INTRO[stage]:
    for source in SOURCES:
     first=next(x for x in m['details'] if x['source']==source and x['class_id']==c)
     later=STAGES[STAGES.index(stage)+1:]
     for k in ['AP','AUROC']:
      values=[next(x[k] for x in metrics_all[(name,s)]['details'] if x['source']==source and x['class_id']==c) for s in later]
      if values and first[k] is not None:assert all(abs(x-first[k])<=1e-8 for x in values)
      retention.append(dict(setting=name,class_id=c,class_name=CLASS_NAMES[c],source=source,metric=k,introduction_stage=stage,first_value=first[k],later_stages=','.join(later),later_values=json.dumps(values),last_minus_first_pp=100*(values[-1]-first[k]) if values and first[k] is not None else None,reason='T3 no later window' if not values else ('undefined support' if first[k] is None else 'fixed output rows and evaluation identity/mask')))
  for source in SOURCES:
   for group,ids in group_ids.items():
    rr=[x for x in final['details'] if x['source']==source and x['class_id'] in ids]
    groups.append(dict(setting=name,source=source,group=group,AP=subset(final,source,ids,'AP'),AUROC=subset(final,source,ids,'AUROC'),positive_label_pairs=sum(x['positive'] for x in rr),negative_label_pairs=sum(x['negative'] for x in rr)))
 bysetting={x['setting']:x for x in summary};final_detail={(name,s,c):next(x for x in metrics_all[(name,'T3')]['details'] if x['source']==s and x['class_id']==c) for name in methods for s in SOURCES for c in range(18)}
 pairs=[('D-BS','D-B'),('D-BS','D-RS'),('D-RS','D-R')];perclass=[];groupdiff=[]
 for a,b in pairs:
  for key in [k for k in summary[0] if k not in ['setting','origin']]:contrasts.append(dict(comparison=a+' minus '+b,metric=key,delta_pp=100*(bysetting[a][key]-bysetting[b][key]),role='primary' if b=='D-B' else 'auxiliary'))
  for s in SOURCES:
   for c in range(18):
    aa=final_detail[(a,s,c)];bb=final_detail[(b,s,c)];assert aa['positive']==bb['positive'] and aa['negative']==bb['negative']
    perclass.append(dict(comparison=a+' minus '+b,source=s,class_id=c,class_name=CLASS_NAMES[c],positive=aa['positive'],negative=aa['negative'],AP_a=aa['AP'],AP_b=bb['AP'],AP_delta_pp=100*(aa['AP']-bb['AP']) if aa['AP'] is not None else None,AUROC_a=aa['AUROC'],AUROC_b=bb['AUROC'],AUROC_delta_pp=100*(aa['AUROC']-bb['AUROC']) if aa['AUROC'] is not None else None,AP_undefined_reason=aa['AP_undefined_reason'],AUROC_undefined_reason=aa['AUROC_undefined_reason']))
   for g,ids in group_ids.items():
    ga=next(x for x in groups if x['setting']==a and x['source']==s and x['group']==g);gb=next(x for x in groups if x['setting']==b and x['source']==s and x['group']==g)
    groupdiff.append(dict(comparison=a+' minus '+b,source=s,group=g,AP_delta_pp=100*(ga['AP']-gb['AP']),AUROC_delta_pp=100*(ga['AUROC']-gb['AUROC'])))
 decomposition={};contrib=[]
 for k in ['AP','AUROC']:
  delta=[metrics_all[('D-BS','T3')]['per_disease'][k][c]-metrics_all[('D-B','T3')]['per_disease'][k][c] for c in range(18)]
  for c,d in enumerate(delta):contrib.append(dict(metric=k,class_id=c,class_name=CLASS_NAMES[c],group='T0_shared' if c in [0,1] else 'new_shared' if c in [6,10,14] else 'CT_only',disease_delta_pp=100*d,contribution_to_final_macro_pp=100*d/18))
  d=dict(total_pp=100*(metrics_all[('D-BS','T3')]['macro'][k]-metrics_all[('D-B','T3')]['macro'][k]),shared_five_pp=100*sum(delta[c] for c in SHARED)/18,CT_only_thirteen_pp=100*sum(delta[c] for c in set(range(18))-set(SHARED))/18,T0_shared_two_pp=100*sum(delta[c] for c in [0,1])/18,new_shared_three_pp=100*sum(delta[c] for c in [6,10,14])/18)
  assert abs(d['shared_five_pp']+d['CT_only_thirteen_pp']-d['total_pp'])<1e-10;assert abs(d['CT_only_thirteen_pp'])<=1e-6;decomposition[k]=d
 out=OUTPUT_ROOT/'outputs/summary'
 for name,rows in [('four_settings',summary),('stage_macros',stage_rows),('per_source_per_class',full),('final_shared_five',[x for x in full if x['stage']=='T3' and x['class_id'] in SHARED]),('groups',groups),('paired_summary',contrasts),('paired_per_class',perclass),('paired_groups',groupdiff),('macro_contributions',contrib),('first_learning_retention',retention)]:
  write(out/(name+'.json'),rows);dumpcsv(out/(name+'.csv'),rows)
 write(out/'D_BS_minus_D_B_decomposition.json',decomposition)
 # Costs reconstruct one independent DINO method, not both encoders and not free reuse.
 costs=read(SOURCE_ROOT/'outputs/heads/dino/costs.json');diag=read(SOURCE_ROOT/'outputs/heads/dino/fit_diagnostics.json');historical=read(SOURCE_ROOT/'outputs/summary/costs.json')['standalone']['dino_B'];current=read(OUTPUT_ROOT/'outputs/compute_cost.json');prep=read(OUTPUT_ROOT/'evidence/preparation_cost.json')
 t0selectionfit=sum(x['seconds'] for x in costs if x.get('method')=='B' and x['stage']=='T0' and x['operation']=='fit');t0selectioneval=sum(x['seconds'] for x in costs if x.get('method')=='B' and x['stage']=='T0' and x['operation']=='evaluation');laterct=sum(x['seconds'] for x in diag if x['method']=='B' and x['stage']!='T0' and x['class_id'] not in SHARED)
 component=[dict(component='DINO dual-source T0 adaptation incl historical failures',seconds=historical['prior_T0_adaptation_seconds'],origin='prior measured'),dict(component='one DINO complete feature extraction incl validation/startup',seconds=historical['feature_extraction_and_native_validation_seconds'],origin='prior measured and startup timestamp estimate'),dict(component='prior stage feature indexing/labels (conservative full-stage dependency allowance)',seconds=historical['stage_feature_index_seconds'],origin='prior measured'),dict(component='T0 shared BCE three candidates; includes first4 CT-only selected rows',seconds=t0selectionfit,origin='prior measured'),dict(component='T0 shared BCE lambda selection evaluation',seconds=t0selectioneval,origin='prior measured'),dict(component='remaining9 CT-only BCE row optimization',seconds=laterct,origin='prior measured per-row solver; surrounding overhead not separately identified'),dict(component='new source BCE10 row optimization',seconds=current['fit_10_rows_seconds'],origin='this batch measured'),dict(component='new stage indexing/label assembly',seconds=sum(x['feature_index_and_label_read_seconds'] for x in current['stage_costs']),origin='this batch measured'),dict(component='D-BS four-stage dev evaluation',seconds=sum(x['evaluation_seconds'] for x in current['stage_costs']),origin='this batch measured')]
 actual=dict(preparation=prep,compute=current,aggregation_seconds=time.monotonic()-start,head_score_storage_bytes=sum(p.stat().st_size for p in (OUTPUT_ROOT/'outputs').rglob('*.npz')),reused_feature_bytes=(SOURCE_ROOT/'outputs/features/dino/features.npy').stat().st_size,reused_label_bytes=sum((SOURCE_ROOT/rel).stat().st_size for rel in read(OUTPUT_ROOT/'freeze.json')['source_asset_sha256'] if rel.startswith('outputs/labels/')),feature_copy_bytes=0,backbone_forward=0,backbone_backward=0,gpu_compute=0,peak_rss_kib=max(prep['max_rss_kib'],current['max_rss_kib'],resource.getrusage(resource.RUSAGE_SELF).ru_maxrss))
 write(out/'costs.json',dict(actual_this_batch=actual,standalone_components=component,standalone_total_seconds=sum(x['seconds'] for x in component),accounting='Component reconstruction, not a new end-to-end benchmark. Prior T0 grid already pays for first4 CT-only rows, so not charged twice. Only one DINO extraction included. Current read/hash/check costs separately measured; imports/code/report/archive preparation not fully timed; no claim of zero feature/storage/method cost.'))
 dumpcsv(out/'standalone_cost_components.csv',component)
 print('FOUR_SETTINGS',json.dumps(summary),flush=True);print('DECOMPOSITION',json.dumps(decomposition),flush=True);print('MAIN_GROUPS',json.dumps([x for x in groupdiff if x['comparison']=='D-BS minus D-B']),flush=True);print('SHARED_CLASS_DELTA',json.dumps([x for x in perclass if x['comparison']=='D-BS minus D-B' and x['class_id'] in SHARED]),flush=True)
if __name__=='__main__':main()
