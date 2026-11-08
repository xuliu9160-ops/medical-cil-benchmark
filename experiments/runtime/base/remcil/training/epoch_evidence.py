"""Shared consumers for committed epoch evidence, including pre-save counters.

Counter events alone never prove a durable training boundary. A matching resume
checkpoint must cover them. Read checkpoint metadata with mmap: no model build,
image access, tensor scan or GPU allocation is needed by accounting consumers.
"""
from pathlib import Path
import fcntl
import json
import torch
from remcil.protocol import canonical_json_bytes, sha256_hex
from remcil.training.checkpoint import _check_format, RESUME_KIND


COUNTER_FIELDS = (
    'source_sample_exposures', 'source_unique_samples', 'source_unique_patients',
    'source_zero_supervision_presentations', 'source_valid_label_decisions',
)


def read_registry(path):
    path=Path(path)
    if not path.exists():return []
    with path.open() as handle:
        fcntl.flock(handle,fcntl.LOCK_SH)
        return [json.loads(line) for line in handle]


def checkpoint_boundary(root, spec, stage, run_id, method, config_sha256,
                        epochs, steps_per_epoch, checkpoint_path=None):
    """Validate the exact durable stage boundary, not just the existence of a file.

    This validates accounting metadata and identity, not model tensor integrity;
    normal checkpoint loading / formal artifact verification owns that check.
    """
    root=Path(root)
    candidates=([Path(checkpoint_path)] if checkpoint_path else
                [root/'checkpoints'/f'complete_{stage}.pt',root/'checkpoints'/f'resume_{stage}.pt'])
    path=next((p for p in candidates if p.exists()),None)
    if path is None:return None
    payload=torch.load(path,map_location='cpu',weights_only=True,mmap=True)
    _check_format(payload)
    identity=payload.get('run_provenance') or {}
    expected={'run_id':run_id,'method':method,'common_config_sha256':config_sha256,
              'protocol_sha256':spec.protocol_sha256}
    if any(identity.get(k)!=v for k,v in expected.items()):raise ValueError('epoch evidence checkpoint identity mismatch')
    if (payload['kind']!=RESUME_KIND or payload['method_name']!=method
        or payload['protocol_sha256']!=spec.protocol_sha256
        or sha256_hex(canonical_json_bytes(payload['protocol_snapshot']))!=spec.protocol_sha256
        or payload['current_stage']!=stage or payload['current_stage_index']!=spec.stage_index(stage)
        or payload['current_head_num_classes']!=spec.cumulative_head_size(stage)
        or payload['seen_class_indices']!=list(spec.seen_class_indices(stage))):
        raise ValueError('epoch evidence checkpoint protocol/stage mismatch')
    epoch=payload['epoch'];step=payload['global_step'];scheduler=payload.get('scheduler_state') or {}
    if (type(epoch) is not int or not 0<=epoch<=epochs or type(step) is not int
        or step!=epoch*steps_per_epoch or scheduler.get('step')!=step
        or scheduler.get('total_steps')!=epochs*steps_per_epoch
        or payload['optimizer_state_dict'] is None or payload['rng_state'] is None):
        raise ValueError('epoch evidence checkpoint epoch/step/runtime mismatch')
    complete=payload.get('consolidation_complete',False)
    if (path.name.startswith('complete_') and not complete) or (complete and epoch!=epochs):
        raise ValueError('epoch evidence invalid consolidation boundary')
    st=path.stat()
    return {'path':str(path),'epoch':epoch,'global_step':step,'consolidation_complete':complete,
            'run_id':run_id,'method':method,'protocol_sha256':spec.protocol_sha256,
            'config_sha256':config_sha256,'model_state_sha256':payload['model_state_sha256'],
            'file_size':st.st_size,'file_mtime_ns':st.st_mtime_ns,
            'validation':'checkpoint metadata and identity; tensor integrity belongs to normal loader'}


def collect_epoch_evidence(*, root, spec, stage, run_id, method, config_sha256,
                           epochs, steps_per_epoch, registry_path, registry=None,
                           report=None, checkpoint_path=None):
    """One merged row per epoch; matching duplicates are not additional exposure."""
    records={};refs={};types={};deferred=[];bound=None
    sources=set(spec.source_names)
    def accept(epoch,raw,ref,report_row=False):
        if type(epoch) is not int or not 1<=epoch<=epochs:raise ValueError('epoch evidence epoch out of range')
        step=raw.get('num_steps') if report_row else raw.get('global_step')
        if type(step) is not int or step!=(steps_per_epoch if report_row else epoch*steps_per_epoch):
            raise ValueError('epoch evidence step mismatch')
        normalized={'epoch':epoch,'global_step':epoch*steps_per_epoch}
        for key in COUNTER_FIELDS:
            value=raw.get('per_'+key if report_row else key)
            if value is None or value=={}:
                if key=='source_sample_exposures':raise ValueError('epoch evidence missing source presentations')
                continue
            if not isinstance(value,dict) or set(value)!=sources or any(type(v) is not int or v<0 for v in value.values()):
                raise ValueError('epoch evidence invalid counter map: '+key)
            normalized[key]=dict(value)
        for key in ('total_valid_labels','origin','source_run','source_report'):
            if key in raw:normalized[key]=raw[key]
        previous=records.setdefault(epoch,{'epoch':epoch,'global_step':epoch*steps_per_epoch})
        for key,value in normalized.items():
            if key in previous and previous[key]!=value:raise ValueError(f'conflicting epoch evidence: {stage}/{epoch}/{key}')
            previous[key]=value
        decisions=previous.get('source_valid_label_decisions')
        if decisions is not None and 'total_valid_labels' in previous and sum(decisions.values())!=previous['total_valid_labels']:
            raise ValueError('epoch evidence valid-decision total mismatch')
        refs.setdefault(epoch,[]).append(ref)
        types.setdefault(epoch,set()).add('stage_report' if report_row else raw.get('event_type','unknown'))
    if report is not None:
        if report.get('stage')!=stage or report.get('epochs',epochs)!=epochs:raise ValueError('epoch evidence report identity/budget mismatch')
        details=report.get('epochs_detail',[]);start=report.get('start_epoch',0)
        if (type(start) is not int or not 0<=start<=epochs or not isinstance(details,list)
            or report.get('epochs_run',len(details))!=len(details) or start+len(details)>epochs):
            raise ValueError('epoch evidence invalid report coverage')
        for epoch,row in enumerate(details,start+1):accept(epoch,row,str(Path(root)/'reports'/f'stage_{stage}.json')+f':epoch{epoch}',True)
    rows=read_registry(registry_path) if registry is None else registry
    pending=[]
    for number,row in enumerate(rows,1):
        if row.get('run_id')!=run_id or row.get('stage')!=stage:continue
        if row.get('event_type') not in ('epoch_complete','epoch_supervision_counts'):continue
        if row.get('method') not in (None,method):raise ValueError('epoch evidence method mismatch')
        ref=f'{registry_path}:line{number}'
        if row['event_type']=='epoch_complete':accept(row.get('epoch'),row,ref)
        else:pending.append((row,ref))
    if pending:
        bound=checkpoint_boundary(root,spec,stage,run_id,method,config_sha256,epochs,steps_per_epoch,checkpoint_path)
        for row,ref in pending:
            epoch=row.get('epoch')
            if type(epoch) is not int or not 1<=epoch<=epochs:raise ValueError('counter event epoch out of range')
            if type(row.get('global_step')) is not int or row['global_step']!=epoch*steps_per_epoch:
                raise ValueError('counter event step mismatch')
            if bound is None or epoch>bound['epoch']:
                deferred.append({'epoch':epoch,'reference':ref,'reason':'not_covered_by_durable_checkpoint'})
                continue
            accept(epoch,row,ref)
            if bound['path'] not in refs[epoch]:refs[epoch].append(bound['path'])
    return {'epochs':records,'evidence':refs,'event_types':{e:sorted(v) for e,v in types.items()},
            'checkpoint_boundary':bound,'deferred_counter_events':deferred,
            'missing_epochs':sorted(set(range(1,epochs+1))-set(records))}
