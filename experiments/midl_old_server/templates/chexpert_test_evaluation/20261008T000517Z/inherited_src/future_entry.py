"""Future owner handoff API. CLI ONLY performs metadata preflight.
No command-line switch can load a model or evaluate true predictions.
The owner must separately call an explicitly authorized function after handoff.
"""
import json,sys,io,hashlib,csv
from pathlib import Path
from runtime import R,read,write,sha,stat,utc
from core import canonical_digest,validate_model_identity,study_max

def authorization_check(config, handoff, action):
    if config.get('mode')!='FUTURE_OWNER_AUTHORIZED':raise PermissionError('PREPARATION_ONLY')
    field='real_evaluation_enabled' if action=='evaluate' else 'real_inference_enabled'
    if config.get(field) is not True:raise PermissionError('EXECUTION_DISABLED')
    if not isinstance(handoff,dict) or handoff.get('action')!=action or not handoff.get('owner') or not handoff.get('authorized_utc') or not handoff.get('resource_assignment'):
        raise PermissionError('EXPLICIT_OWNER_HANDOFF_REQUIRED')
    if handoff.get('plan_sha256')!=config.get('plan_sha256') or handoff.get('config_sha256')!=canonical_digest(config):raise PermissionError('HANDOFF_IDENTITY_MISMATCH')
    if action=='full_inference' and not config.get('accepted_forward_compatibility'):raise PermissionError('SMALL_FORWARD_ACCEPTANCE_REQUIRED')
    return True

def preflight(config=None):
    config=read(R/'configs/future_inference.disabled.json') if config is None else config
    checks={
      'plan':sha(R/'evaluation_plan.json')==config['plan_sha256'],
      'view':sha(R/'view_policy.json')==config['view_policy_sha256'],
      'data':sha(R/'private/all_images.json')==config['data_manifest_sha256'],
      'slots':sha(R/'private/model_slots.json')==config['model_slots_sha256'],
      'thresholds':sha(R/'private/inherited/B/outputs/B_internal_study_thresholds.csv')==config['threshold_sha256']}
    for name in ['src/core.py','src/evaluation.py','src/future_entry.py','src/original_preprocessing.py','src/runtime.py']:
        checks[name]=sha(R/name)==config.get('source_sha256',{}).get(name)
    checks['model_code_manifest']=sha(R/'evidence/frozen_model_code_manifest.json')==config.get('model_code_manifest_sha256')
    slots=read(R/'private/model_slots.json');changed=[]
    for s in slots:
        now=stat(s['checkpoint'])
        if now!=s['checkpoint_stat'] or not s['ready_metadata']:changed.append(s['slot_id'])
    checks['all_slots_unchanged']=not changed
    if not all(checks.values()):raise ValueError('FROZEN_INPUT_CHANGED: '+str(checks)+' '+str(changed))
    return {'status':'PASS_METADATA_PREFLIGHT_ONLY','utc':utc(),'checks':checks,'real_inference_enabled':config['real_inference_enabled'],'real_evaluation_enabled':config['real_evaluation_enabled'],'models_loaded':0}

def cache_identity(model_hash, input_hash, config, model_code_hash, head):
    return canonical_digest({'model_tensor_sha256':model_hash,'input_identity_sha256':input_hash,'decoder_sha256':config['source_sha256']['src/original_preprocessing.py'],'forward_adapter_sha256':config['source_sha256']['src/future_entry.py'],'model_code_manifest_sha256':model_code_hash,'head':head,'batch':8,'dtype':'float32','device':config['device'],'eval':True,'deterministic':True,'TF32':False,'TTA':False,'sigmoid_once':True})

def _future_torch():
    # No subprocess library discovery and no process-external environment edits.
    import ctypes,ctypes.util
    ctypes.CDLL('libdl.so.2');original=ctypes.util.find_library
    ctypes.util.find_library=lambda name:'libdl.so.2' if name=='dl' else (_ for _ in ()).throw(RuntimeError('unapproved library probe'))
    try:import torch
    finally:ctypes.util.find_library=original
    torch.set_num_threads(1);torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
    return torch

def run_authorized_inference(config,handoff):
    """Deliberately has no CLI caller. This function was NOT run in preparation."""
    action=handoff.get('action') if isinstance(handoff,dict) else None
    if action not in ['acceptance_only','full_inference']:raise PermissionError('wrong action')
    authorization_check(config,handoff,action);preflight(config)
    if config.get('device') is None:raise PermissionError('DEVICE_OWNER_UNASSIGNED')
    if action=='full_inference':
        acceptance=read(R/config['accepted_forward_compatibility'])
        if acceptance.get('status')!='PASS' or acceptance.get('plan_sha256')!=config['plan_sha256'] or acceptance.get('device')!=config['device'] or acceptance.get('data_manifest_sha256')!=config['data_manifest_sha256'] or acceptance.get('source_sha256')!=config['source_sha256']:
            raise PermissionError('ACCEPTANCE_IDENTITY_MISMATCH')
    import numpy as np
    torch=_future_torch()
    from original_preprocessing import decode_radiograph_uint8,Radiograph2DLoader
    sys.path.insert(0,str(R/'private/frozen_model_code'))
    from remcil.training.checkpoint import load_checkpoint
    from remcil.protocol import ProtocolSpec
    for q in read(R/'evidence/frozen_model_code_manifest.json'):
        if sha(R/'private/frozen_model_code/remcil'/q['relative'])!=q['sha256']:raise ValueError('MODEL_SOURCE_HASH_MISMATCH')
    codehash=sha(R/'evidence/frozen_model_code_manifest.json');proto=ProtocolSpec.from_dict(read(R/'private/inherited/protocol.json'))
    records=sorted(read(R/'private/eligible_frontal.json'),key=lambda q:q['image_id']);slots=read(R/'private/model_slots.json')
    if action=='acceptance_only':records=records[:8];slots=slots[:1]
    # Serial reads; only uint8 resized arrays retained, no original image export.
    xs=[]
    for q in records:
        p=Path(q['file'])
        if stat(p)!=q['stat_end']:raise ValueError('IMAGE_STAT_CHANGED')
        blob=p.read_bytes()
        if hashlib.sha256(blob).hexdigest()!=q['sha256']:raise ValueError('IMAGE_HASH_MISMATCH')
        xs.append(decode_radiograph_uint8(io.BytesIO(blob)))
        if stat(p)!=q['stat_end']:raise ValueError('IMAGE_CHANGED_DURING_READ')
    x=np.stack(xs);input_hash=canonical_digest({'ordered_content':[(q['image_id'],q['sha256']) for q in records],'uint8_tensor_sha256':hashlib.sha256(x.tobytes()).hexdigest()})
    cache=R/'private/future_cache';cache.mkdir(exist_ok=True);outputs=[];dataset_passes=0;batch_calls=0
    for slot in slots:
        before=stat(slot['checkpoint']);loaded=load_checkpoint(Path(slot['checkpoint']),proto,expected_kind='canonical',expected_stage='T3' if slot['stage']=='Joint' else slot['stage'])
        validate_model_identity(slot,loaded.model_state_sha256)
        if before!=stat(slot['checkpoint']):raise ValueError('CHECKPOINT_CHANGED_DURING_LOAD')
        model=loaded.model.to(config['device']);model.eval();head=model.head.num_classes
        identity=cache_identity(loaded.model_state_sha256,input_hash,config,codehash,head)
        file=cache/(identity+'.npy');sidecar=cache/(identity+'.json')
        if action=='acceptance_only':
            normal=Radiograph2DLoader()._normalise(x[0]);adapter=(torch.from_numpy(x[:1]).unsqueeze(1).float()/255.-.5)/.25
            if not torch.equal(normal,adapter[0]):raise ValueError('PREPROCESSING_MISMATCH')
            with torch.inference_mode():
                first=model(normal[None].to(config['device']));second=model(adapter.to(config['device']));batch=model(((torch.from_numpy(x).unsqueeze(1).float()/255.-.5)/.25).to(config['device']))
            if not torch.allclose(first,second,rtol=1e-5,atol=1e-7) or not torch.isfinite(batch).all():raise ValueError('B_FORWARD_COMPATIBILITY_FAILED')
            write('private/future_forward_acceptance.json',{'status':'PASS','utc':utc(),'device':config['device'],'plan_sha256':config['plan_sha256'],'data_manifest_sha256':config['data_manifest_sha256'],'source_sha256':config['source_sha256'],'model_hash':loaded.model_state_sha256,'shape':list(batch.shape),'max_abs':float((first-second).abs().max()),'logits_saved':False,'acceptance_only':True})
            return {'status':'ACCEPTANCE_ONLY_STOPPED','no_full_matrix_started':True}
        if file.exists() or sidecar.exists():
            if not(file.exists() and sidecar.exists()):raise ValueError('PARTIAL_CACHE_REQUIRES_OWNER_REVIEW')
            meta=read(sidecar)
            if meta['identity']!=identity or sha(file)!=meta['sha256']:raise ValueError('CACHE_HASH_MISMATCH_NO_OVERWRITE')
            probs=np.load(file,allow_pickle=False);cached=True
        else:
            batches=[]
            with torch.inference_mode():
                for n in range(0,len(x),8):
                    batch=(torch.from_numpy(x[n:n+8]).unsqueeze(1).float()/255.-.5)/.25
                    batches.append(model(batch.to(config['device'])).sigmoid().cpu().numpy());batch_calls+=1
            probs=np.concatenate(batches);dataset_passes+=1;cached=False
            if probs.shape!=(len(records),head) or not np.isfinite(probs).all() or ((probs<0)|(probs>1)).any():raise ValueError('INVALID_FORWARD_OUTPUT')
            tmp=file.with_suffix('.npy.partial')
            with tmp.open('wb') as handle:np.save(handle,probs,allow_pickle=False)
            tmp.replace(file);write(sidecar,{'identity':identity,'sha256':sha(file),'shape':list(probs.shape),'model_hash':loaded.model_state_sha256,'input_hash':input_hash,'plan_sha256':config['plan_sha256'],'utc':utc()})
        if probs.shape!=(len(records),head) or not np.isfinite(probs).all() or ((probs<0)|(probs>1)).any():raise ValueError('INVALID_CACHE_SHAPE_OR_PROBABILITIES')
        outputs.append({'slot_id':slot['slot_id'],'cache':str(file.relative_to(R)),'cache_sha256':sha(file),'identity':identity,'cached':cached,'model_hash':loaded.model_state_sha256,'input_hash':input_hash})
        write('private/future_inference_index.json',{'status':'IN_PROGRESS','plan_sha256':config['plan_sha256'],'config_sha256':canonical_digest(config),'data_manifest_sha256':config['data_manifest_sha256'],'image_order':[q['image_id'] for q in records],'slots':outputs,'dataset_passes_this_invocation':dataset_passes,'batch_forward_calls_this_invocation':batch_calls})
        del model,loaded
    write('private/future_inference_index.json',{'status':'COMPLETE','plan_sha256':config['plan_sha256'],'config_sha256':canonical_digest(config),'data_manifest_sha256':config['data_manifest_sha256'],'image_order':[q['image_id'] for q in records],'slots':outputs,'logical_slots':len(outputs),'dataset_passes_this_invocation':dataset_passes,'batch_forward_calls_this_invocation':batch_calls,'utc':utc()})
    return {'status':'INFERENCE_COMPLETE_EVALUATION_NOT_AUTO_STARTED','logical_slots':len(outputs)}

def run_authorized_evaluation(config,handoff):
    authorization_check(config,handoff,'evaluate');preflight(config)
    import numpy as np
    from evaluation import evaluate_arrays
    index=read(R/'private/future_inference_index.json')
    if index['status']!='COMPLETE' or index['plan_sha256']!=config['plan_sha256'] or index['data_manifest_sha256']!=config['data_manifest_sha256']:raise ValueError('MISSING_OR_MISMATCHED_PREDICTIONS')
    records=sorted(read(R/'private/eligible_frontal.json'),key=lambda q:q['image_id'])
    if index['image_order']!=[q['image_id'] for q in records]:raise ValueError('IMAGE_ORDER_MISMATCH')
    slots=read(R/'private/model_slots.json');known={s['slot_id'] for s in slots};pred={}
    for q in index['slots']:
        if q['slot_id'] not in known or q['slot_id'] in pred:raise ValueError('UNKNOWN_OR_DUPLICATE_SLOT')
        p=R/q['cache']
        if not p.resolve().is_relative_to(R/'private/future_cache') or sha(p)!=q['cache_sha256']:raise ValueError('PREDICTION_HASH_OR_PATH_MISMATCH')
        ids,pats,sp=study_max(np.load(p,allow_pickle=False),[r['study'] for r in records],[r['patient'] for r in records]);pred[q['slot_id']]=sp
    result=evaluate_arrays(slots,read(R/'private/studies.json'),pred,list(csv.DictReader(open(R/'private/inherited/B/outputs/B_internal_study_thresholds.csv'))),read(R/'evaluation_plan.json'))
    write('private/future_test_results.json',result)
    return {'status':'COMPLETE','real_test_results_are_private':True}

def main():
    if len(sys.argv)!=1:raise SystemExit('This preparation CLI accepts no execution flags; metadata preflight only.')
    print(json.dumps(preflight(),indent=2))
if __name__=='__main__':main()
