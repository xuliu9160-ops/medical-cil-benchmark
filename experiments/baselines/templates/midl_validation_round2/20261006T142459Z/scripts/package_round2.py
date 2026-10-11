from common import *
import shutil,tarfile,tempfile,csv,math,time

def recompute(root):
 checks=[]
 for pool in [14,20]:
  f=root/'outputs'/f'pool{pool}_selection_results.csv'
  if not f.exists():continue
  rows=list(csv.DictReader(f.open()));tests=list(csv.DictReader((root/'outputs'/f'pool{pool}_test_points.csv').open()));dev=list(csv.DictReader((root/'outputs'/f'pool{pool}_dev_points.csv').open()));assert len(dev)==pool*3
  for q in rows:
   if q['status']!='SELECTED':continue
   t=next(t for t in tests if t['seed']==q['seed'] and t['key']==q['key']);assert abs(float(q['test_mAP'])-float(t['mAP']))<1e-12;assert abs(float(q['test_Fws'])-max(float(t[k]) for k in t if k.startswith('loss_')))<1e-12
   if q['criterion'] in ['max_mAP','constrained']:
    candidates=[x for x in dev if x['seed']==q['seed'] and (q['criterion']=='max_mAP' or float(x['Fws'])<=float(q['epsilon']))];v=max(float(x['mAP']) for x in candidates);ties=[x for x in candidates if abs(float(x['mAP'])-v)<=1e-12];w=min(float(x['Fws']) for x in ties);winner=min(x['key'] for x in ties if abs(float(x['Fws'])-w)<=1e-12);assert winner==q['key']
  checks.append({'pool':pool,'rows':len(rows),'selected_values_and_primary_winners_recomputed':True})
  flips=root/'outputs'/f'pool{pool}_negative_flips.csv'
  if flips.exists():
   for row in csv.DictReader(flips.open()):
    if row['status']!='VALID':continue
    n=int(row['positive_records']);assert sum(int(row[k]) for k in ['old1_new1','old1_new0','old0_new1','old0_new0'])==n
    if n:assert abs(float(row['sensitivity_change'])-(int(row['old0_new1'])-int(row['old1_new0']))/n)<1e-12
 stages=root/'outputs/T_stage_completion.csv'
 if stages.exists():
  rows=list(csv.DictReader(stages.open()));total=sum(int(x['new_formal_updates']) for x in rows);assert total==read(root/'completion.json')['T']['saved_formal_updates'];checks.append({'formal_saved_updates_recomputed':total})
 return checks

def main():
 lock=(R/'queue/package.lock').open('a+');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);os.nice(19);start=time.monotonic()
 stage=Path(tempfile.mkdtemp(prefix='package_',dir=R/'tmp'));files=[]
 for name in ['REPORT.md','completion.json','plan.json','plan.sha256','training_freeze.json','training_freeze.sha256','reference_adoption_map.json','adoption_69_final.json','SERVER_ASSET_INDEX.csv','COMMANDS.sh','source_roots.json']:
  p=R/name
  if p.exists():files.append(p)
 files+=list((R/'scripts').glob('*.py'))+list((R/'configs').glob('*.json'))+list((R/'code/formal/src').rglob('*.py'))
 files+=[p for p in (R/'outputs').rglob('*') if p.is_file() and p.suffix in ['.json','.csv','.png','.svg','.pdf']]
 for pattern in ['*_T0_audit.json','*_acceptance.json','*_technical.json','device_lease_gpu*.json','input_package_verification.json','adoption_inconsistencies.json','setup_repairs.json','statistical_population_repair.json','formal_copy_integrity.json','Joint_common_T0_proof.json','S_CPU_benchmark.json','paired_draw_manifest.json','analysis_pool*_verification.json','B2_validation_cache_inputs.json','M_completion.json','M_PAPER_SELECTION.json','M_REPLACEMENT_MAP.csv']:
  files+=list((R/'evidence').glob(pattern))
 for p in sorted(set(files)):
  relative=p.relative_to(R);dest=stage/relative;dest.parent.mkdir(parents=True,exist_ok=True);shutil.copyfile(p,dest)
 checks=recompute(stage);(stage/'package_recompute.json').write_text(json.dumps({'status':'PASS','checks':checks,'raw_ids_exported':False,'checkpoints_predictions_images_exported':False},indent=2))
 entries=[{'path':str(p.relative_to(stage)),'bytes':p.stat().st_size,'sha256':sha(p)} for p in sorted(stage.rglob('*')) if p.is_file()];manifest={'created_utc':utc(),'entries':entries,'file_count_excluding_manifest':len(entries),'payload_bytes':sum(x['bytes'] for x in entries),'no_recursive_self_hash':True};(stage/'package_manifest.json').write_text(json.dumps(manifest,indent=2));write(R/'package_manifest.json',manifest)
 name='midl_validation_round2_light.tar.gz';archive=R/(name+'.partial')
 with tarfile.open(archive,'w:gz',compresslevel=1) as t:
  for p in sorted(stage.rglob('*')):
   if p.is_file():t.add(p,arcname=str(p.relative_to(stage)),recursive=False)
 target=R/name
 if target.exists():
  history=R/'package_history';history.mkdir(exist_ok=True);previous=history/(sha(target)+'_'+name)
  if not previous.exists():shutil.copyfile(target,previous)
 os.replace(archive,target);digest=sha(target);(R/(name+'.sha256')).write_text(digest+'  '+name+'\n');extract=Path(tempfile.mkdtemp(prefix='unpack_verify_',dir=R/'tmp'))
 with tarfile.open(target,'r:gz') as t:t.extractall(extract,filter='data')
 actual=read(extract/'package_manifest.json');assert actual==manifest
 for e in entries:
  p=extract/e['path'];assert p.stat().st_size==e['bytes'] and sha(p)==e['sha256'],e['path']
 assert len([p for p in extract.rglob('*') if p.is_file()])==len(entries)+1
 independent=recompute(extract);write(R/'package_validation.json',{'status':'PASS','utc':utc(),'archive':str(target),'archive_sha256':digest,'archive_bytes':target.stat().st_size,'members':len(entries)+1,'actual_extract_and_all_members_verified':True,'independent_recomputation':independent,'seconds':time.monotonic()-start,'source_completion':read(extract/'completion.json')['overall']})
 shutil.rmtree(stage);shutil.rmtree(extract);print('package verified',target,digest,flush=True)
if __name__=='__main__':main()
