#!/usr/bin/env python3
"""Prepare immutable joint manifests/configs from two existing frozen releases."""
import argparse, json, hashlib, statistics, subprocess, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from remcil.references.joint_data import joint_datasets, JointStream
from remcil.data.synthetic import epoch_batch_sizes, samples_drawn
from remcil.training.runner import RunPlan
from remcil.training.provenance import git_state
from remcil.references.joint import sha


def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        if json.loads(path.read_text())!=value:raise ValueError(f'prepared artifact changed: {path}')
        return
    with path.open('x') as f:json.dump(value,f,indent=2);f.write('\n')


def prepare(root,out):
    if (out/'suite.json').exists():raise ValueError('prepared suite is immutable')
    out.mkdir(parents=True,exist_ok=True)
    files={};jobs=[];lower=[];group=[]
    protocols=[('three_stage','release_v0.1.1_seed2027_r3','formal_v011_s2027_20260909_r3',1),
               ('four_stage','release_v0.2.0_4stage_seed2027_r1','formal_v020_4stage_s2027_20260912_r1',0)]
    for label,old_suite,prefix,gpu in protocols:
        original=root/'experiments/formal'/old_suite
        planpath=original/'plan.json';plan=RunPlan.from_json(planpath);spec=plan.spec
        provider,datasets=joint_datasets(plan)
        stream=JointStream(spec,datasets,plan.config.batch_size,plan.config.base_data_order_seed)
        # Derive budget from actual frozen continuous-run stage records and config.
        vanilla=root/'experiments/formal'/f'{prefix}_vanilla'
        stages=[json.loads((vanilla/'reports'/f'stage_{s}.json').read_text()) for s in spec.stage_names]
        assert all(s['epochs']==plan.config.epochs_per_stage and s['epochs_run']==s['epochs'] and s['start_epoch']==0 for s in stages)
        assert all(all(e['extra_loss_mean'] is None for e in s['epochs_detail']) for s in stages)
        budget=sum(s['optimizer_steps'] for s in stages)
        lower.append({'protocol':label,'run_id':vanilla.name,'reuse_as':'Fine-tuning (Vanilla)',
            'evidence':str(vanilla),'stage_updates':[s['optimizer_steps'] for s in stages],
            'extra_loss':None,'method_state':'none','definition':'sequential introduced_only masked BCE; no replay/teacher/importance'})
        support={s:ds.support() for s,ds in datasets.items()}
        manifest_dir=out/label/'manifests';manifest_dir.mkdir(parents=True,exist_ok=True)
        for s,ds in datasets.items():
            path=manifest_dir/f'{s}_joint.jsonl';path.write_bytes(ds.encoded_bytes());files[str(path)]=sha(path)
            # The original cache is reused read-only; no image corpus hashes.
            cache=Path(plan.data['image_cache_dir'] if s=='native_2d' else plan.data['volume_cache_dir'])
            missing=[r['processed_path'] for r in ds.records if not (cache/r['processed_path']).is_file()]
            if missing:raise ValueError(f'joint processed paths absent: {missing[:3]}')
        write(out/label/'support.json',support)
        budgetinfo={'matched_updates':budget,'maximum_updates':2*budget,'ct_anchor_union_steps':stream.steps_per_epoch,
            'matched_source_exposures':stream.exposure(0,budget),'maximum_source_exposures':stream.exposure(0,2*budget),
            'matched_effective_passes':{s:n/len(datasets[s]) for s,n in stream.exposure(0,budget).items()},
            'original_cil_stage_updates':[s['optimizer_steps'] for s in stages],
            'original_cil_source_exposures':{src:sum(samples_drawn(epoch_batch_sizes(len(provider.train_datasets(st['stage'])[src]),plan.config.batch_size[src],False),st['steps_per_epoch'])*st['epochs'] for st in stages) for src in spec.source_names},
            'original_cil_exposure_basis':'frozen source pool sizes, actual recorded step counts, short-tail cycling policy',
            'drop_last':False,'batch_size':plan.config.batch_size,'source_weights':{'native_2d':.5,'native_3d':.5}}
        write(out/label/'budget.json',budgetinfo)
        for p in [planpath,Path(plan.protocol_path),out/label/'support.json',out/label/'budget.json']:
            files[str(p)]=sha(p)
        for p in Path(plan.data['manifest_dir']).glob('*.parquet'):files[str(p)]=sha(p)
        runid=f'formal_joint_{label}_s2027_20260913_r1'
        config={'schema_version':1,'run_id':runid,'run_tier':'formal','run_root':str(root/'experiments/formal'/runid),
            'original_plan':str(planpath),'original_suite':str(original/'suite.json'),'gpu':gpu,
            'freeze':str(out/'release_freeze.json'),'matched_steps':budget,'max_steps':2*budget,
            'validation_interval':budget//10,'union_manifest_sha256':{s:ds.manifest_sha256 for s,ds in datasets.items()},
            'learning_rate_schedule':'one global 10% warmup + cosine to 0.1x at matched budget; extension stays at 0.1x, no optimizer reset',
            'extension':{'trigger_dev_map_gain':0.002,'min_improvement':0.001,'patience':3,
                'rule':'at matched budget, mean(last 2 dev mAP)-mean(previous 2)>=0.002 and final within 0.002 of best dev; no test access',
                'max_multiplier':2},
            'checkpoint_selection':{'matched':'exact matched update, fixed','extra':'highest dev mAP among extension checkpoints; earliest tie'},
            'supervision':'union of original stage-encoded masks; targets zero outside retained mask; no newly revealed labels',
            'sampling':'CT-anchor union epochs, independent per-source shuffled passes; short source tails retained; absolute update cursor',
            'initialization':'scratch from original model/head seed 2027; full 18-row head from update zero',
            'evaluation':'fixed silver test after all training and dev-only decisions; original final-stage old/new class groups; Joint F/BWT N/A',
            'comparison_note':'offline empirical reference, not a guaranteed upper bound; protocol and GPU differences are disclosed'}
        p=out/label/'config.json';write(p,config);files[str(p)]=sha(p)
        jobs.append({'protocol':label,'config':str(p),'run_id':runid,'run_root':config['run_root'],'gpu':gpu})
        for method in ['vanilla','er','lwf','ewc','mas','derpp']:
            run=root/'experiments/formal'/f'{prefix}_{method}'
            report=json.loads((run/'reports/stage_T0.json').read_text());env=json.loads((run/'environment.json').read_text());identity=json.loads((run/'provenance.json').read_text())
            gpuindex=env['CUDA_VISIBLE_DEVICES']
            group.append({'protocol':label,'method':method,'run_id':run.name,'gpu':gpuindex,
                'common_config_sha256':identity['common_config_sha256'],'git':identity['git'],
                'model_init_seed':plan.config.model_init_seed,'head_init_seed':plan.config.head_init_seed,
                'initialization':env['initialization'],'pretrained_weights':env['pretrained_weights'],
                'source_checkpoint_sha256':report['source_model_state_sha256'],'start_epoch':report['start_epoch'],
                'epochs_run':report['epochs_run'],'updates':report['optimizer_steps'],
                'T0_model_state_sha256':report['canonical_model_state_sha256'],'T0_mAP':report['evaluation']['cumulative_mauprc'],
                'epoch_losses':[r['current_loss_mean'] for r in report['epochs_detail']],
                'epoch_valid_labels':[r['total_valid_labels'] for r in report['epochs_detail']],
                'T0_extra_losses':[r['extra_loss_mean'] for r in report['epochs_detail']],
                'evidence_files':[str(run/'reports/stage_T0.json'),str(run/'environment.json'),str(run/'provenance.json')]})
    write(out/'fine_tuning_reuse.json',lower);write(out/'T0_audit.json',group)
    write(out/'suite.json',{'suite_id':out.name,'jobs':jobs,'frozen_files':files,
        'reference_scope':'two independent final joint models; no phase-prefix joint, no oracle labels',
        'gpu_assignment_reason':'three-stage reference shares Blackwell with all original three-stage methods; four-stage uses Ada; four-stage cross-GPU limitation retained'})
    print(json.dumps({'suite':str(out),'jobs':jobs,'counts':[json.loads((out/j['protocol']/'support.json').read_text()) for j in jobs]},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();prepare(a.root.resolve(),a.out.resolve())
