"""CPU-only inventory, immutable source streams, initialization and configurations."""
import csv,gzip,json,math,platform,sys
from pathlib import Path
import torch
from separate import *
from remcil.training.runner import _write_json
ROOT=Path('@WORKSPACE@/MD-MCIL');SUITE=ROOT/'independent_runs/unified_vs_separate_20260919'
CODE=ROOT/'code/unified-vs-separate-20260919'
PLANS={'four':ROOT/'experiments/formal/release_v0.2.0_4stage_seed2027_r1/plan.json',
 'three':ROOT/'experiments/formal/release_v0.1.1_seed2027_r3/plan.json'}
# Locate three-stage plan from existing Joint binding (do not infer its directory).
PLANS['three']=Path(json.loads((ROOT/'experiments/formal/formal_joint_three_stage_s2027_20260913_r1/resolved_config.json').read_text())['original_plan'])

def write_csv(path,rows):
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in rows for k in r)));w.writeheader();w.writerows(rows)

def main():
    torch.set_num_threads(1);assert not torch.cuda.is_initialized()
    jobs=[];refs=[];exposures=[];inventory=[];resources=[];bindings={};stream_paths={}
    for protocol,pp in PLANS.items():
        plan=RunPlan.from_json(pp);spec=plan.spec;provider=plan.build_provider()
        frozen_plan=SUITE/'plans'/f'{protocol}.json';_write_json(frozen_plan,json.loads(pp.read_text()))
        bindings[str(frozen_plan)]=sha(frozen_plan);bindings[str(Path(plan.protocol_path))]=sha(plan.protocol_path)
        for path in Path(provider.manifest_dir).glob('*.parquet'):bindings[str(path)]=sha(path)
        datasets={stage:{s:source_dataset(provider,s,stage) for s in spec.source_names} for stage in spec.stage_names}
        for stage,ds in datasets.items():
            steps=math.ceil(len(ds['native_3d'])/plan.config.batch_size['native_3d'])
            for si,source in enumerate(spec.source_names):
                batches=[]
                for epoch in range(plan.config.epochs_per_stage):
                    batches+=cil_indices(len(ds[source]),plan.config.batch_size[source],steps,source_order_seed(epoch_order_seed(plan.config.base_data_order_seed,epoch),si,2))
                records=dataset_records(ds[source]);payload={'protocol':protocol,'source':source,'stage':stage,'pool_size':len(ds[source]),
                    'records':records,'records_sha256':record_digest(ds[source]),'batches':batches,'total_steps':len(batches),'save_interval':steps,
                    'order_evidence':'deterministic reconstruction; historical ordered batch IDs not recorded'}
                path=SUITE/'plans'/f'{protocol}_{source}_{stage}.json.gz'
                with gzip.open(path,'wt') as f:json.dump(payload,f)
                stream_paths[protocol,source,stage]=str(path);bindings[str(path)]=sha(path)
                exposures.append({'protocol':protocol,'mode':'cil','source':source,'stage':stage,'pool':len(records),'updates':len(batches),'exposures':sum(map(len,batches)),
                    'effective_passes':sum(map(len,batches))/len(records),'batch_size':plan.config.batch_size[source],'stream_sha256':sha(path)})
        for method in ('vanilla','mas','joint'):
            name=(f'formal_v020_4stage_s2027_20260912_r1_{method}' if protocol=='four' else f'formal_v011_s2027_20260909_r3_{method}') if method!='joint' else f'formal_joint_{protocol}_stage_s2027_20260913_r1'
            run=ROOT/'experiments/formal'/name
            status=json.loads((run/'status.json').read_text());assert status['status']=='COMPLETED',run
            ref={'protocol':protocol,'method':method,'run_root':str(run),'reuse':'QUALIFIED_WITH_LIMITATIONS','stages':list(spec.stage_names) if method!='joint' else [spec.stage_names[-1]]}
            refs.append(ref)
            for stage in ref['stages']:
                label=stage if method!='joint' else 'matched'
                ck=run/'checkpoints'/(f'canonical_{stage}.pt' if method!='joint' else 'matched.pt')
                pred=run/'predictions'/f'test_{label}.parquet';metric=run/'metrics'/f'test_{label}_per_class.json'
                for path in (ck,pred,metric,run/'resolved_config.json',run/'environment.json'):
                    assert path.is_file(),path
                    inventory.append({'protocol':protocol,'method':method,'stage':stage,'path':str(path),'bytes':path.stat().st_size,'sha256':sha(path),'reuse':'yes'})
                cp=torch.load(ck,map_location='cpu',weights_only=False,mmap=True);state=cp['model_state_dict']
                assert model_state_sha256(state)==cp['model_state_sha256']
                out=SUITE/'evidence/exports'/f'U_{protocol}_{method}_{stage}.pt';atomic_save(out,state)
                resources.append({'protocol':protocol,'system':'U','method':method,'stage':stage,'source':'system','parameters':sum(v.numel() for v in state.values()),
                    'weight_payload_bytes':tensor_bytes(state),'weight_file_bytes':out.stat().st_size,'kind':'CPU_measured_export','checkpoint':str(ck),
                    'model_sha256':cp['model_state_sha256'],'training_gpu_hours':status.get('wall_seconds',0)/3600 if method=='joint' else None,
                    'training_time_kind':'historical_end_to_end' if method=='joint' else 'unavailable_pending_log_reconstruction'})
                del cp,state
            ref['T0_model_sha256']=next((r['model_sha256'] for r in resources if r['protocol']==protocol and r['method']==method and r['stage']=='T0'),None)
        if protocol=='four':
            jc=json.loads((ROOT/'experiments/formal/formal_joint_four_stage_s2027_20260913_r1/resolved_config.json').read_text())
            unions={s:source_dataset(provider,s,spec.stage_names[-1],True) for s in spec.source_names}
            from remcil.references.joint_data import JointStream
            js=JointStream(spec,unions,plan.config.batch_size,plan.config.base_data_order_seed)
            for source in spec.source_names:
                ds=unions[source];assert ds.manifest_sha256==jc['union_manifest_sha256'][source]
                batches=[js.indices(pos//js.steps_per_epoch)[source][pos%js.steps_per_epoch] for pos in range(jc['matched_steps'])]
                path=SUITE/'plans'/f'four_{source}_joint.json.gz'
                with gzip.open(path,'wt') as f:json.dump({'source':source,'stage':spec.stage_names[-1],'pool_size':len(ds),'records':dataset_records(ds),
                    'records_sha256':record_digest(ds),'batches':batches,'total_steps':len(batches),'save_interval':jc['validation_interval']},f)
                stream_paths['four',source,'joint']=str(path);bindings[str(path)]=sha(path)
                exposures.append({'protocol':'four','mode':'joint','source':source,'stage':'final','pool':len(ds),'updates':len(batches),'exposures':sum(map(len,batches)),
                    'effective_passes':sum(map(len,batches))/len(ds),'batch_size':plan.config.batch_size[source],'stream_sha256':sha(path)})
        for method in (('vanilla','mas','joint') if protocol=='four' else ('mas',)):
            for source in spec.source_names:
                jid=f'uvs_{protocol}_{method}_{source}_20260919_r1';stages=[spec.stage_names[-1]] if method=='joint' else list(spec.stage_names)
                model=make_model(plan,source,stages[0]);init=SUITE/'initialization'/f'{protocol}_{source}_{"joint" if method=="joint" else "T0"}.pt'
                if not init.exists():atomic_save(init,model.state_dict())
                assert model_state_sha256(torch.load(init,map_location='cpu',weights_only=False))==model_state_sha256(model.state_dict())
                bindings[str(init)]=sha(init)
                cfg={'id':jid,'suite':str(SUITE),'protocol':protocol,'plan':str(frozen_plan),'source':source,'method':method,'seed':2027,
                    'run_root':str(SUITE/'runs'/jid),'initialization':'reconstructed_public_scratch_before_T0','pretrained_weights':None,'initial_state_path':str(init),
                    'initial_state_sha256':model_state_sha256(model.state_dict()),'streams':{t:stream_paths[protocol,source,'joint' if method=='joint' else t] for t in stages}}
                path=SUITE/'configs'/f'{jid}.json';_write_json(path,cfg);bindings[str(path)]=sha(path);jobs.append({**cfg,'config':str(path)})
                del model
    write_csv(SUITE/'evidence/inventory.csv',inventory);write_csv(SUITE/'evidence/exposure_budget.csv',exposures)
    write_csv(SUITE/'system_resources.csv',resources)
    _write_json(SUITE/'suite.json',{'jobs':jobs,'references':refs,'new_training_jobs':len(jobs),'unified_retrains':0,'extra_option':'B','status':'WAITING_FOR_PREDECESSORS'})
    _write_json(SUITE/'evidence/data_config_hashes.json',bindings)
    _write_json(SUITE/'evidence/environment.json',{'python':sys.version,'torch':torch.__version__,'platform':platform.platform(),'cuda_initialized':torch.cuda.is_initialized()})
    assert not torch.cuda.is_initialized();print(json.dumps({'jobs':len(jobs),'reference_runs':len(refs),'inventory_files':len(inventory),'exposure_rows':len(exposures)}))
if __name__=='__main__':main()
