"""V2 identity/exclusion/bootstrap accounting; no scientific metric redefinition."""
import csv,json,collections,datetime
from pathlib import Path
from runtime import B,R,read,write
V=B/'revisions/isbi_v2_20261003';Q=R/'independent_runs/coordination_20260919'
def csvout(path,rows):
 fields=list(dict.fromkeys(k for r in rows for k in r))
 with Path(path).open('w') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows({k:('NA' if v is None else json.dumps(v) if isinstance(v,(dict,list)) else v) for k,v in r.items()} for r in rows)
def excluded_catalog():
 q=read(Q/'state.json')['jobs'];rows=[]
 for m in read(B/'EXCLUDED_V2.json'):
  state=q.get(m['effective_queue_job_id'],{}).get('status','UNKNOWN');rows.append({**m,'latest_status':state,'status':state,'enters_paper':False,'include_in_paper':False,'role':'v2_excluded_comparison','server_path':m['run_root']})
 csvout(V/'EXCLUDED_TASKS.csv',rows)
 for ref in read(B/'HISTORICAL_REFERENCES_V2.json'):
  rows.append({**ref,'seed':2027,'run_id':ref['reference_run_id'],'server_path':ref['reference_path'],'enters_paper':False,'include_in_paper':False,'role':'v2_excluded_historical_setting','status':'HISTORICAL_RETAINED'})
 csvout(B/'derived/EXCLUDED_RUN_CATALOG.csv',rows)
 return rows

def enrich(c,long,stages,catalog):
 from bootstrap_v2 import collect
 bs=collect();counts=dict(collections.Counter(x['status'] for x in bs));c['E_2027_systems']={k:v for k,v in c['E_2027_systems'].items() if 'mas_lambda_' not in k};c['revision']='isbi_v2_20261003';c['bootstrap']={'comparisons_required':6,'status_counts':counts,'resamples_per_comparison':1000,'resource':'CPU only','does_not_replace_seed_SD':True}
 c['priorities']['P3']={'analysis_tasks':1,'comparison_rows':6,'statuses':counts}
 c['all_requested_tables_figures_have_three_seeds']=c['three_seed_settings_complete']==23
 if counts.get('COMPLETED',0)!=6:c['status']='IN_PROGRESS'
 c['removed_comparisons']=25;c['cancelled_common_T0_preparations']=2;c['new_strength_sequences']=6;c['new_strength_formal_updates']=108720;c['new_strength_T0_trainings']=0
 c['historical_T0_accounting']='Original pre-revision manifest preserved; no removed logical run or delayed T0 had started at revision. Counts of actual completed/started T0 therefore preserved.'
 # Separate dev stage summaries read the same frozen summaries; do not feed them into test metrics.
 seen=set();dev=[]
 for row in long:
  if row.get('split')!='dev':continue
  key=(row['run_id'],row['stage']);
  if key in seen:continue
  seen.add(key);file=Path(row['source_file']).with_name(Path(row['source_file']).name.replace('_per_class','_summary'))
  if not file.exists():continue
  s=read(file);dev.append({'protocol_family':row['protocol_family'],'method':row['method'],'method_key':row['method_key'],'lambda_mas':row.get('lambda_mas'),'system':row['system'],'seed':row['seed'],'run_id':row['run_id'],'system_result_id':row['system_result_id'],'stage':row['stage'],'split':'dev','mAP':s.get('cumulative_mauprc'),'F':s.get('average_forgetting'),'source_file':str(file),'unit':'fraction_0_1','aggregation':'original per-model frozen evaluator; S-full source models kept distinct'})
 csvout(B/'derived/DEV_MODEL_STAGE_SUMMARY.csv',dev)
 return c

def documentation(c,validation):
 failures=[v for v in validation if v['status']!='PASS']
 (B/'README.md').write_text('''# ISBI v2 live evidence

Read completion.json → MISSING_OR_BLOCKED.md → derived/RUN_SUMMARY.csv → derived/SEED_SUMMARY.csv → derived/paired_patient_bootstrap.csv.

Target: 55 systems / 61 required model sequences; 23 paper settings × 3 seeds = 69 rows. P1: 45 systems / 51 models. P2: 10 systems / 10 models. P3: one CPU analysis, exactly six patient-paired CXR Cardiomegaly final T3 AUROC contrasts. No completion claim until completion.status is COMPLETED.

Twenty-five unstarted comparisons were cancelled. Their settings, including all historical 2027 rows, are excluded from the main tables; EXCLUDED_V2.json and derived/EXCLUDED_RUN_CATALOG.csv retain identities. Two unstarted delayed T0 preparations were cancelled. Ten common T0 dependencies remain; actual training history is separate. Existing outputs and old ZIPs are retained.

The additional formal MAS lambdas are 0.5 and 0.25 at seeds 2027/2028/2029. Lambda 1 uses original formal MAS, never compact C0/A1/C2/FIX05. Each new run reuses its own seed's complete formal MAS T0 and unmodified Omega/anchor, then trains T1–T3 at 6040 updates each: 108720 new updates total and zero new T0 training. See revisions/isbi_v2_20261003/MAS_T0_AUDIT.json and CONFIG_DIFFS.json. Effective lambda is checked after state restoration and at each training stage.

Only ../coordination_20260919/scheduler.py schedules GPU and low-priority CPU jobs. JOB_OVERRIDES.json records cancellation/priority changes without overwriting old job declarations. Seed 2028 uses GPU0; 2029 GPU1; new 2027 MAS strengths GPU1. Current qualified workers were preserved. E uses seven corrected systems; S-full FT 2027 uses original CXR plus corrected CT. Historical Joint GPU0 and U/CT cross-card exceptions remain.

AP/AUROC/mAP/F are unrounded fractions; displayed percent/percentage-point values multiply by 100. Disease-first legal-source aggregation precedes seed mean/sample SD (ddof=1). Joint has only its offline endpoint and F=NA. Long tables include dev/test and mask/supervision identities. Patient bootstrap is conditional on fixed models and does not replace seed SD. No additional plots, searches or paper-derived analyses.

Refresh: environment/venv/bin/python -B scripts/report_v2.py [--pack], from the project root with the full script path. Finalizer is scripts/finalize_v2.py. Do not run old preparation/register/report scripts over the v2 manifests. Queue refresh is idempotent through the saved revision commands. Large checkpoints/predictions stay on server; SERVER_ASSET_INDEX.csv records paths and fingerprints.
''')
 (B/'VALIDATION_REPORT.md').write_text('# ISBI v2 validation\n\n55 systems, 61 sequences, 69 paper rows and 23 settings are asserted by generators and aggregation. Exactly 25 comparisons and two unused delayed T0 dependencies cancelled; no running worker was stopped.\n\n'+f'Available stage metric reconstructions: {len(validation)}; failures: {len(failures)}. Actual runtime hash/budget/state gates apply before future stages; future checks are not claimed passed.\n\n'+json.dumps(c,indent=2)+'\n')
 (B/'derived/BOOTSTRAP_METHOD.md').write_text('''Exactly six final_difference contrasts: formal MAS lambda 0.25/0.5 minus formal MAS lambda 1, separately per seed 2027/2028/2029, T3 test native_2d Cardiomegaly AUROC. Historical algorithm: code/mas-round3-snapshot-20260923/scripts/mas_round3/evaluate.py draws(), and mas_round2/evaluate.py weighted_metrics(). The full frozen source patient population is resampled using one numpy Generator multinomial call of size 1000; all images inherit patient multiplicity and the same weights are used for both models. The disease mask is applied after patient draws. Seed = little-endian integer from first 8 bytes of SHA256('20270925:four:<training seed>:native_2d'). Undefined draws remain undefined and are not replaced. Linear 2.5/97.5% quantiles use finite differences only; none finite means NA. Point estimate is the full-test AUROC difference, not bootstrap mean. Raw differences and intervals are fractions; multiply by 100 for AUROC percentage points. Full cohort, patient IDs, labels and masks must match without intersection; labels/masks are checked against the frozen silver-test manifest using original label encoding. Patient identifiers are never printed into user-facing output. No GPU use. Pending pairs never borrow historical compact-method estimates.
''')
