from common import *
import yaml,subprocess,collections
private=read(R/'private/ct_six_records.json');d=read(R/'outputs/D_six_records.json');mapping=yaml.safe_load((R/'private/ct_label_mapping.yaml').read_text())['ct_rate']['silver_labels']['class_renames'];protocols={'benchmark_v0.1.1':P/'data/benchmark_v0.1.1/protocol.json','vanilla_pilot_20260909T033208Z':P/'independent_runs/vanilla_pilot_20260909T033208Z/protocol.json'};summ=[]
for version,path in protocols.items():
 proto=read(path);classes=proto['global_classes'];files=sorted((R/'private').glob('ct_'+version+'_ctrate_*.json'))
 for f in files:
  for rec in read(f):
   x=next(x for x in private if x['id']==rec['id']);row=rec['record'];csvrow=next(q['row'] for hits in x['csv'].values() for q in hits);vals={mapping.get(k,k):v for k,v in csvrow.items()};y=row['global_target_vector'];m=row['source_valid_label_mask'];diff=[]
   for i,c in enumerate(classes):
    observed=vals.get(c) in ['0','1'];mask=bool(int(m[i]));target=int(y[i]);
    if mask!=observed or (observed and target!=int(vals[c])):diff.append(c)
   summ.append({'id':x['id'],'version':version,'manifest':f.stem.split(version+'_',1)[1],'difference_classes_to_csv':diff,'protocol_sha256':sha(path)})
# Earliest v0.1.0 manifest lacks a colocated frozen protocol; avoid assuming order.
for pub,x in zip(d['records'],private):
 pub['version_label_comparisons']=[q for q in summ if q['id']==x['id']];pub['v010_label_mapping_status']='NOT_ASSERTED: no colocated protocol in original v0.1.0 root; matching rows preserved privately'
 verifications=[];seen={}
 for q in x.get('log_resolved_paths',[]):
  f=Path(q['resolved'])
  if not f.is_file():continue
  if str(f) not in seen:seen[str(f)]={'sha256':sha(f),'bytes':f.stat().st_size,'inode':f.stat().st_ino}
  verifications.append({'log':Path(q['log']).name,'line':q['line'],**seen[str(f)],'matches_frozen_processed_checksum':seen[str(f)]['sha256']==pub['processed_checksum']})
 pub['resolved_log_file_verifications']=verifications
 # Consumed records are multiple reads; WP7 has one matching reconstruction write.
 pub['history_interpretation']='all matching records retained; repeated consumed entries do not establish overwrite; QC is copied WP7 evidence, not an independent conversion'
code=Path(read(P/'independent_runs/vanilla_pilot_20260909T033208Z/pilot_config.json')['code_root']);commit=subprocess.check_output(['git','--no-optional-locks','-C',str(code),'rev-parse','HEAD'],text=True).strip();dirty=subprocess.check_output(['git','--no-optional-locks','-C',str(code),'status','--porcelain'],text=True).strip();support=code/'src/remcil/pilot_support.py';text=support.read_text();assert 'MD-MCIL-pilot-v1:' in text and 'anonymous("native_3d",row.sample_key)' in text
publiccode={'actual_code_commit':commit,'actual_code_dirty':bool(dirty),'pilot_support_sha256':sha(support),'actual_code_is_symlink':code.is_symlink(),'sample_formula_verified_in_executed_bridge':True,'binding_order':'shared journal then private journal; last record for reconstruction wins within that processing order','cache_key':'SHA256(prefix + source + full scan_id), verified six cases','exact_replay':'EXACT_REPLAY_UNAVAILABLE','reason':'code matches; historical numeric environment equality remains unproved'};d['code_provenance']=publiccode;d['v010_limit']='matching early manifest rows retained; no claimed class comparison without exact frozen early class order';write(R/'outputs/D_six_records.json',d);write(R/'outputs/D_version_label_comparisons.json',summ);write(R/'private/ct_execution_source.json',{'code_root':str(code),'resolved':str(code.resolve()),**publiccode});print('D historical comparisons',len(summ),'differing',sum(bool(q['difference_classes_to_csv']) for q in summ))
