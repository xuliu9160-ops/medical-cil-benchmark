#!/usr/bin/env python3
"""One durable queue job. Exit status is written even if the controller disappears."""
import argparse,dataclasses,json,os,time,traceback
from pathlib import Path
from remcil.training.runner import RunPlan,RunResult,_write_json
from remcil.cli.registry import build_method
from remcil.training.run_lock import RunDirectoryLock,process_identity
from remcil.training.provenance import environment,git_state,append_event
from remcil.training.checkpoint import architecture_sha256
from cr_suite_support import read,verify_run,sha


def run(suite_path,task_id,attempt):
    suite=read(suite_path);task=next(t for t in suite['tasks'] if t['id']==task_id);out=Path(suite['root'])
    exit_path=out/'logs'/f'{task_id}_attempt{attempt}_exit.json'
    record={'task':task_id,'attempt':attempt,'process':process_identity(os.getpid()),'gpu':os.environ.get('CUDA_VISIBLE_DEVICES'),
            'started_unix':time.time(),'run_id':task['run_id']}
    _write_json(out/'logs'/f'{task_id}_attempt{attempt}_child.json',record)
    code=0
    try:
        release=read(out/'code_release.json')
        current=git_state()
        if current['dirty'] or current['commit']!=release['git']['commit']:raise ValueError('frozen execution code changed')
        with RunDirectoryLock(task['run_root']):
            if task['kind']=='resource':
                from qualify_cr import qualify
                result=qualify(suite,int(os.environ['CUDA_VISIBLE_DEVICES']),task['run_root'])
            else:
                frozen=read(out/'resource_freeze.json')
                checked=[task['plan'],task['method_config']]
                import_descriptor=read(task['plan'])['run'].get('t0_import')
                if import_descriptor:checked.append(import_descriptor)
                for path in checked:
                    if sha(path)!=frozen['files'][path]:raise ValueError('frozen task config changed')
                plan=RunPlan.from_json(task['plan']);plan=dataclasses.replace(plan,config=dataclasses.replace(plan.config,run_id=task['run_id']))
                method=build_method(task['method_config'])[0];runner=plan.build_runner(method)
                status_path=runner.layout.root/'status.json'
                if status_path.exists() and read(status_path).get('status')=='COMPLETED':
                    result=verify_run(task)
                elif task['kind']=='shared_t0':
                    runner._admit();runner.layout.prepare()
                    _write_json(runner.layout.root/'provenance.json',runner._identity)
                    _write_json(runner.layout.root/'environment.json',environment())
                    _write_json(runner.layout.root/'resolved_config.json',{'run':plan.config.to_dict(),'data':plan.data,'method':method.describe()})
                    stage=runner.run_stage(plan.spec.stage_names[0])
                    result=RunResult(run_id=task['run_id'],protocol_id=plan.spec.protocol_id,protocol_sha256=plan.spec.protocol_sha256,
                        config_sha256=plan.config.config_sha256,architecture_sha256=architecture_sha256(plan.config.model_config),method_name=method.name)
                    result.stages.append(stage)
                    _write_json(runner.layout.manifest,runner._manifest(result))
                    result=verify_run(task)
                    _write_json(status_path,{'status':'COMPLETED','scope':'shared T0 only','eligible_for_main_table':False,
                                            'wall_seconds':time.time()-record['started_unix']})
                else:
                    result=runner.run()
                    # A successful train remains recorded even if later validation fails.
                    result=verify_run(task)
    except BaseException as error:
        code=1;record.update(error=repr(error),traceback=traceback.format_exc(),transient=isinstance(error,OSError))
        traceback.print_exc()
    record.update(exit_code=code,finished_unix=time.time(),status='COMPLETED' if code==0 else 'FAILED')
    _write_json(exit_path,record);append_event(out/'registry.jsonl',{'event':'job_exit',**record})
    return code

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--task',required=True);p.add_argument('--attempt',type=int,required=True)
    a=p.parse_args();raise SystemExit(run(a.suite,a.task,a.attempt))
