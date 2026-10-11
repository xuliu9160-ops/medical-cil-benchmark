"""Verify measured exposure for every epoch, including pre-resume history.

A checkpoint's total steps or an expected budget is not evidence of exposure.
Only measured epoch records from reports and/or the append-only registry count.
"""
from __future__ import annotations
import fcntl
import json
from pathlib import Path


class ExposureCoverageError(RuntimeError):
    pass


def verify_epoch_coverage(*, run_id, method, stage, epochs, steps_per_epoch,
                          exposures_per_epoch, report, registry_path):
    seen={};sources={};duplicates=0
    expected=dict(exposures_per_epoch)
    def accept(epoch, steps, exposure, source):
        nonlocal duplicates
        if type(epoch) is not int or not 1<=epoch<=epochs:
            raise ExposureCoverageError(f'{run_id}/{stage}: epoch index outside budget: {epoch}')
        if type(steps) is not int or steps!=steps_per_epoch:
            raise ExposureCoverageError(f'{run_id}/{stage}/epoch{epoch}: wrong measured update count')
        if not isinstance(exposure,dict) or set(exposure)!=set(expected) or any(type(v) is not int or v<0 for v in exposure.values()):
            raise ExposureCoverageError(f'{run_id}/{stage}/epoch{epoch}: missing/invalid measured source exposure')
        if exposure!=expected:
            raise ExposureCoverageError(f'{run_id}/{stage}/epoch{epoch}: exposure differs from frozen budget: {exposure}')
        value=(steps,exposure)
        if epoch in seen:
            if seen[epoch]!=value:raise ExposureCoverageError(f'conflicting duplicate epoch {epoch}')
            duplicates+=1
        seen[epoch]=value;sources.setdefault(epoch,[]).append(source)
    if report is not None:
        details=report.get('epochs_detail',[]);start=report.get('start_epoch',0)
        if type(start) is not int or not 0<=start<=epochs or not isinstance(details,list) or report.get('epochs_run',len(details))!=len(details) or start+len(details)>epochs:
            raise ExposureCoverageError(f'{run_id}/{stage}: inconsistent epoch report coverage')
        if report.get('epochs',epochs)!=epochs:
            raise ExposureCoverageError(f'{run_id}/{stage}: report epoch budget differs')
        for index,row in enumerate(details,start+1):
            accept(index,row.get('num_steps'),row.get('per_source_sample_exposures'),f'report:epoch{index}')
    registry_path=Path(registry_path)
    if registry_path.exists():
        with registry_path.open() as handle:
            fcntl.flock(handle,fcntl.LOCK_SH)
            for number,line in enumerate(handle,1):
                try:row=json.loads(line)
                except json.JSONDecodeError as error:
                    raise ExposureCoverageError(f'incomplete registry record at line {number}') from error
                if row.get('run_id')!=run_id:continue
                recorded_method=row.get('method')
                if recorded_method is not None and recorded_method!=method:
                    raise ExposureCoverageError(f'run ID has conflicting method identity at registry line {number}')
                if row.get('event_type')!='epoch_complete' or row.get('stage')!=stage:continue
                epoch=row.get('epoch');step=row.get('global_step')
                if type(epoch) is not int or type(step) is not int or step!=epoch*steps_per_epoch:
                    raise ExposureCoverageError(f'{run_id}/{stage}: registry epoch/global_step mismatch at line {number}')
                accept(epoch,steps_per_epoch,row.get('source_sample_exposures'),f'registry:line{number}')
    missing=sorted(set(range(1,epochs+1))-set(seen))
    if missing:
        raise ExposureCoverageError(f'{run_id}/{stage}: incomplete exposure coverage; missing epochs {missing}; do not infer them from checkpoint steps')
    return {'status':'PASS','coverage_version':1,'run_id':run_id,'stage':stage,
            'expected_epochs':epochs,'covered_epochs':sorted(seen),'duplicate_records_checked':duplicates,
            'source_exposures_total':{s:sum(seen[e][1][s] for e in seen) for s in expected},
            'evidence':{str(e):sources[e] for e in sorted(sources)},'registry_path':str(registry_path)}


def verify_suite_exposures(suite):
    plan_path=Path(suite['plan']);plan=json.loads(plan_path.read_text())
    protocol_path=Path(plan['protocol'])
    if not protocol_path.is_absolute():protocol_path=plan_path.parent/protocol_path
    budget=json.loads((protocol_path.parent/'training_budget.json').read_text())
    epochs=plan['run']['epochs_per_stage'];results=[]
    for job in suite['jobs']:
        root=Path(job['run_root']);status_path=root/'status.json'
        if not status_path.exists() or json.loads(status_path.read_text()).get('status')!='COMPLETED':
            raise ExposureCoverageError(f'{job["method"]}: formal run not yet COMPLETED')
        stages=[]
        for expected in budget['stages']:
            stage=expected['stage'];steps,remainder=divmod(expected['optimizer_steps'],epochs)
            if remainder:raise ExposureCoverageError('update budget not divisible by epochs')
            path=root/'reports'/f'stage_{stage}.json'
            report=json.loads(path.read_text()) if path.exists() else None
            stages.append(verify_epoch_coverage(run_id=job['run_id'],method=job['method'],stage=stage,
                epochs=epochs,steps_per_epoch=steps,exposures_per_epoch=expected['exposures_per_epoch'],
                report=report,registry_path=Path(plan['run']['output_dir'])/'registry.jsonl'))
        results.append({'method':job['method'],'run_id':job['run_id'],'stages':stages})
    return {'status':'PASS','coverage_version':1,'methods':results}
