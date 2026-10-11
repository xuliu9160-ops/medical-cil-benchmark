"""Read small metadata/stat only; checkpoint contents are never opened."""
import csv,time,collections
from runtime import *
from core import CLASSES,first_legal_stage

def main():
    guard();start=time.monotonic();cpu=time.process_time()
    a0=read(B/'asset_catalog.json');astate=read(B/'asset_catalog_with_state.json');assert len(a0['assets'])==30
    indexed={(a['key'],a['seed']):a for a in astate['assets']};cost=list(csv.DictReader(open(B/'outputs/B_inference_cost.csv')));ci={(q['key'],int(q['seed']),q['stage']):q for q in cost};assert len(ci)==len(cost)==111
    proto=read(R/'private/inherited/protocol.json');plan=read(R/'evaluation_plan.json');slots=[];configs=[];missing=[]
    for a in a0['assets']:
        a1=indexed[a['key'],a['seed']];assert a['config']==a1['config']
        configs.append({'key':a['key'],'seed':a['seed'],'config':a['config'],'source_status':a['source_status'],'run_id':a['run_id'],'logical_id':a['logical_id'],'completed':a['completed']})
        current_status=Path(a['run_root'])/'status.json'
        statusrecord={'path':str(current_status),'sha256':sha(current_status),'content':read(current_status)} if current_status.exists() else None
        for s in a['stages']:
            st=s['stage'];s1=next(t for t in a1['stages'] if t['stage']==st);c=s['checkpoints'][0];c1=s1['checkpoints'][0];co=ci[(a['key'],a['seed'],st)];p=Path(c['path']);now=stat(p)
            assert c['path']==c1['path']==co['checkpoint']
            same=now is not None and all(now[k]==c1[k] for k in ['bytes','mtime_ns'])
            hashsame=c1.get('model_tensor_sha256')==co['model_hash']
            complete=bool(a['completed'] and a1['completed'] and a['source_status'].get('status')=='COMPLETED')
            slot={'slot_id':f'{a["key"]}:{a["seed"]}:{st}','key':a['key'],'seed':a['seed'],'stage':st,'run_id':a['run_id'],'logical_id':a['logical_id'],'method_parameters':a['config'].get('method',{}),'config_sha256':__import__('core').canonical_digest(a['config']),'checkpoint':str(p),'checkpoint_exists':now is not None,'checkpoint_stat':now,'parent_directory_stat':stat(p.parent),'frozen_checkpoint_stat':{k:c1.get(k) for k in ['bytes','mtime_ns']},'stat_matches_frozen':same,'completion_confirmed':complete,'completion_source':{'B_catalog_completed':a['completed'],'B_source_status':a['source_status'],'current_run_status':statusrecord,'B_inference_cost_row':co},'model_tensor_sha256':co['model_hash'],'header_model_hash':c1.get('model_tensor_sha256'),'existing_hashes_agree':hashsame,'hash_provenance':['B/asset_catalog_with_state.json checkpoint header','B/outputs/B_inference_cost.csv actual B load model tensor hash'],'current_tensor_rehash':'NOT_RUN_NO_MODEL_LOAD','file_sha256':c1.get('sha256'),'file_hash_scope':'no current checkpoint file hash computed; historical tensor hash verified only at B load; stat continuity is not cryptographic content revalidation','first_legal_classes':[{'name':q['name'],'global_class_id':q['global_class_id'],'first_stage':q['first_legal_stage']} for q in plan['classes']],'learned_classes':[q['name'] for q in plan['classes'] if st=='Joint' or int(q['first_legal_stage'][1:])<=int(st[1:])]}
            slot['ready_metadata']=complete and same and hashsame
            slots.append(slot)
            if not slot['ready_metadata']:missing.append(slot['slot_id'])
    assert len(slots)==111 and sum(q['stage']=='Joint' for q in slots)==3
    assert {q['seed'] for q in slots}=={2027,2028,2029}
    assert len({q['key'] for q in slots if q['stage']!='Joint'})==9
    write('private/model_slots.json',slots);write('private/model_configurations.json',configs)
    thresholds=list(csv.DictReader(open(B/'outputs/B_internal_study_thresholds.csv')));expected='eacabe4a2076b45346e76d1c9f143c2ad1e1ad572f4720926dba6dcfceb37ba2';assert sha(B/'outputs/B_internal_study_thresholds.csv')==expected
    tmap={(q['key'],int(q['seed']),int(q['class_id']),q['point']):q for q in thresholds};assert len(tmap)==len(thresholds)==300
    bindings=[];jointpairs=[];gaps=[]
    for slot in slots:
        for cl in plan['classes']:
            if cl['name'] not in slot['learned_classes']:continue
            for point in ['sensitivity90','youden']:
                key=(slot['key'],slot['seed'],cl['global_class_id'],point);q=tmap.get(key);expectedstage='Joint' if slot['stage']=='Joint' else cl['first_legal_stage']
                ok=q is not None and q['stage_locked']==expectedstage and q['class_name']==cl['name'] and q['threshold']!='' and q['reason']==''
                row={'slot_id':slot['slot_id'],'key':slot['key'],'seed':slot['seed'],'stage':slot['stage'],'class_id':cl['global_class_id'],'class_name':cl['name'],'point':point,'threshold':q['threshold'] if q else None,'source_key':list(key),'stage_locked':q['stage_locked'] if q else None,'source_sha256':expected,'status':'AVAILABLE' if ok else 'MISSING_OR_MISMATCH'}
                bindings.append(row)
                if not ok:gaps.append(row)
    for seed in [2027,2028,2029]:
        for key in sorted({s['key'] for s in slots if s['stage']!='Joint'}):
            for cl in plan['classes']:
                for point in ['sensitivity90','youden']:
                    q=tmap.get((key,seed,cl['global_class_id'],point))
                    jointpairs.append({'table':'Joint_with_frozen_old_threshold','old_slot':f'{key}:{seed}:{cl["first_legal_stage"]}','joint_slot':f'joint:{seed}:Joint','class_id':cl['global_class_id'],'class_name':cl['name'],'point':point,'threshold_source_key':[key,seed,cl['global_class_id'],point],'threshold':q['threshold'] if q else None,'threshold_sha256':expected,'status':'AVAILABLE' if q else 'MISSING_FROZEN_OLD_THRESHOLD','Consolidation_note':'endpoint update comparison only, no retention window' if cl['first_legal_stage']=='T3' else None})
    write('private/threshold_bindings.json',bindings);write('private/joint_old_threshold_pairs.json',jointpairs)
    selection=B2/'outputs/pool14_selection_lock.json';sel=read(selection);membership=[]
    for q in sel['selections']:
        inside=any(s['key']==q.get('key') and s['seed']==q['seed'] for s in slots)
        membership.append({k:q[k] for k in ['seed','criterion','epsilon','key','status'] if k in q}|{'preparation_membership':'NO_SELECTION' if q.get('key') is None or q.get('status')!='SELECTED' else 'IN_PREPARED_MATRIX' if inside else 'OUT_OF_PREPARED_MATRIX'})
    write('private/internal_dev_selection_lock.json',sel)
    write('evidence/selection_membership.json',{'source':'B2 outputs/pool14_selection_lock.json','source_sha256':sha(selection),'source_frozen_utc':sel['utc'],'pool':sel['pool'],'rows':membership,'expansion_forbidden':True,'pool20':'NOT_FROZEN_AT_THIS_SNAPSHOT; no future selection imported automatically'})
    groups=collections.defaultdict(list)
    for s in slots:groups[s['model_tensor_sha256']].append(s['slot_id'])
    write('private/model_state_groups.json',dict(groups))
    res={'status':'PASS_METADATA_ONLY' if not missing and not gaps else 'PARTIAL','checked_utc':utc(),'logical_slots':len(slots),'incremental_slots':108,'joint_slots':3,'configuration_count_excluding_joint':9,'complete_record_slots':sum(s['completion_confirmed'] for s in slots),'checkpoint_stat_matching_slots':sum(s['stat_matches_frozen'] for s in slots),'existing_tensor_hash_agreement_slots':sum(s['existing_hashes_agree'] for s in slots),'ready_metadata_slots':sum(s['ready_metadata'] for s in slots),'missing_or_changed_slots':missing,'unique_historical_model_states':len(groups),'conditional_future_forward_groups':len(groups),'actual_forward_calls_this_run':0,'forward_reuse_condition':'fresh actual loaded tensor identity + same ordered image bytes/preprocessing/model code/head/FP32/eval/batch/device acceptance identity; no reuse merely by method/seed or checkpoint filename','threshold_rows':len(thresholds),'threshold_sha256':expected,'threshold_bindings':len(bindings),'threshold_gaps':len(gaps),'Joint_old_threshold_pairs':len(jointpairs),'first_legal_classes':plan['classes'],'scope_of_PASS':'completion records, historical hashes and current stat only; no present model load or tensor/file hash verification','wall_seconds':time.monotonic()-start,'cpu_seconds':time.process_time()-cpu}
    write('model_asset_readiness.json',res)
    # Only source text is copied; no weights/checkpoints/predictions/environments.
    root=B/'code/formal/src/remcil';copied=[]
    for p in sorted(root.rglob('*.py')):
        dest=R/'private/frozen_model_code/remcil'/p.relative_to(root);dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(p.read_bytes());copied.append({'relative':str(p.relative_to(root)),'sha256':sha(p),'bytes':p.stat().st_size})
    write('evidence/frozen_model_code_manifest.json',copied)
    config={'mode':'PREPARATION_ONLY','real_inference_enabled':False,'real_evaluation_enabled':False,'owner_handoff':None,'accepted_forward_compatibility':None,'device':None,'batch_size':8,'dtype':'float32','eval':True,'deterministic':True,'TF32':False,'autocast':False,'num_workers':0,'CPU_threads':1,'automatic_resume':False,'cache_write_root':'private/future_cache','logical_slots':111,'plan_sha256':sha(R/'evaluation_plan.json'),'view_policy_sha256':sha(R/'view_policy.json'),'data_manifest_sha256':sha(R/'private/all_images.json'),'model_slots_sha256':sha(R/'private/model_slots.json'),'threshold_sha256':expected}
    write('configs/future_inference.disabled.json',config);print(res,flush=True)
if __name__=='__main__':main()
