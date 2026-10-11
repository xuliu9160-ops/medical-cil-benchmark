"""Auditable T0 reuse: online replay states are collected during the shared stream."""
import dataclasses,json,copy
from pathlib import Path
import torch
from remcil.training.method import MethodAdapter
from remcil.training.checkpoint import load_checkpoint, model_state_sha256
from remcil.training.rng import capture_rng_state,restore_rng_state
from remcil.training.provenance import append_event
from remcil.compensation.statistics import preserve_rng


@dataclasses.dataclass(frozen=True)
class T0Config:
    methods: dict
    @classmethod
    def from_dict(cls,raw):
        if raw['method']!='shared_t0' or raw['schema_version']!=1:raise ValueError('invalid shared T0 config')
        return cls(raw['method_hyperparameters']['methods'])
    def hyperparameters(self):return {'methods':self.methods}


class SharedT0(MethodAdapter):
    """One Vanilla trajectory, with exact zero-old-class baseline bookkeeping.

    ER/DER++ observe actual pre-update outputs and online unique encounters.
    EWC/MAS estimate importance at the legal T0 boundary. No replay/regularizer
    acts on the T0 optimizer, and no final-model relogitting is performed.
    """
    name='shared_t0'
    def __init__(self,config):
        self.config=config;self.adapters={};self.saved={};self.complete=False
    def on_stage_start(self,ctx):
        if ctx.stage_index!=0:raise ValueError('SharedT0 may only train T0')
        from remcil.cli.registry import entry_for
        for name,config in self.config.methods.items():
            adapter=entry_for(name).from_dict(config)
            if name in self.saved:adapter.load_state_dict(self.saved[name])
            adapter.on_stage_start(ctx);self.adapters[name]=adapter
    def extra_loss(self,model,current):
        for adapter in self.adapters.values():
            extra=adapter.extra_loss(model,current)
            if extra is not None:raise ValueError('T0 collector encountered an anti-forgetting term')
        return None
    def post_step(self,model,current):
        for adapter in self.adapters.values():adapter.post_step(model,current)
    def on_epoch_end(self,ctx,epoch):
        for adapter in self.adapters.values():adapter.on_epoch_end(ctx,epoch)
    @preserve_rng
    def on_stage_end(self,ctx):
        for adapter in self.adapters.values():adapter.on_stage_end(ctx)
        self.complete=True
    def state_dict(self):
        return {'collected_states':{n:a.state_dict() for n,a in self.adapters.items()} if self.adapters else self.saved,
                'complete':self.complete}
    def load_state_dict(self,state):
        if state:self.saved=state['collected_states'];self.complete=state['complete']
    def describe(self):
        return {**super().describe(),'name':self.name,'hyperparameters':self.config.hyperparameters(),
                'auxiliary':'one shared T0, not an additional complete-sequence experimental method'}


def import_t0(runner):
    """Convert an explicitly compatible source T0 into THIS run's complete state.

    The descriptor is frozen with the run, and the preparation script verifies
    pixel/label/mask membership and all training settings. Models/checkpoints
    retain their true source identities in t0_adoption.json and registry events.
    """
    from remcil.training.runner import RunPlan,StageContext,_write_json
    from remcil.training.optimizer import build_optimizer
    from remcil.training.scheduler import build_scheduler
    descriptor=json.loads(Path(runner.config.t0_import).read_text())
    if descriptor.get('compatibility')!='VERIFIED':raise ValueError('T0 compatibility not established')
    source_plan=RunPlan.from_json(descriptor['source_plan'])
    stage=runner.spec.stage_names[0]
    for key in ('model_config','optimizer','epochs_per_stage','batch_size','base_data_order_seed','model_init_seed','head_init_seed','warmup_ratio','min_lr_ratio','drop_last'):
        if source_plan.config.to_dict()[key]!=runner.config.to_dict()[key]:raise ValueError('T0 training setting mismatch: '+key)
    if source_plan.spec.source_sampling.to_dict()!=runner.spec.source_sampling.to_dict():raise ValueError('T0 source stream policy differs')
    if runner.spec.introduced_classes(stage)!=source_plan.spec.introduced_classes(0):raise ValueError('T0 class order differs')
    source=load_checkpoint(descriptor['resume'],source_plan.spec,expected_kind='resume',expected_stage=source_plan.spec.stage_names[0])
    canonical=load_checkpoint(descriptor['canonical'],source_plan.spec,expected_kind='canonical')
    if source.run_provenance and source.run_provenance['common_config_sha256']!=source_plan.config.config_sha256:
        raise ValueError('source T0 run config no longer matches checkpoint provenance')
    if source.model_state_sha256!=canonical.model_state_sha256:raise ValueError('import T0 resume/canonical model disagreement')
    expected=descriptor.get('model_state_sha256')
    if expected and canonical.model_state_sha256!=expected:raise ValueError('wrong source T0 model')
    if source.epoch!=runner.config.epochs_per_stage:raise ValueError('T0 epoch budget differs')
    steps=len(runner._build_loader(stage,0))
    if source.global_step!=steps*runner.config.epochs_per_stage:raise ValueError('T0 update budget differs')
    model=source.model.to(runner.device)
    optimizer=build_optimizer(model,runner.config.optimizer)
    scheduler=build_scheduler(optimizer,runner._scheduler_config(steps))
    ctx=StageContext(runner.spec,stage,0,model,optimizer,scheduler,steps,runner.config.epochs_per_stage,
                     None,None,runner.layout.root,runner.device,lambda:runner._estimation_loaders(stage))
    # New CR statistics use the compatible final T0 model and current T0 images.
    if runner.method.name.startswith('cr_'):
        runner.method.on_stage_start(ctx)
        source.restore_runtime(optimizer,scheduler)
        runner.method.payload['step']=source.global_step
        runner.method.on_stage_end(ctx)
    else:
        if not source.consolidation_complete or source.method_name!='shared_t0':
            raise ValueError('baseline requires complete online-collected T0 method state')
        collected=source.method_state.get('collected_states',{})
        if runner.method.name not in collected:raise ValueError('missing method-specific T0 state')
        runner.method.load_state_dict(collected[runner.method.name])
        source.restore_runtime(optimizer,scheduler)
    if model_state_sha256(model.state_dict())!=source.model_state_sha256:raise ValueError('T0 extraction changed model weights')
    source_root=Path(descriptor['canonical']).parent.parent
    record={**descriptor,'target_run':runner.config.run_id,'method':runner.method.name,
            'actual_model_state_sha256':source.model_state_sha256,'physical_training_performed_in_source_run':True,
            'target_statistics_extracted_without_model_update':runner.method.name.startswith('cr_'),
            'baseline_state_rule':'exact online-collected state, not final-model reconstructed replay'}
    _write_json(runner.layout.root/'t0_adoption.json',record)
    # Preserve actual measured epoch evidence, including unique source coverage.
    source_report=json.loads((source_root/'reports'/f'stage_{stage}.json').read_text())
    evidence={}
    def accept(epoch,exposure,record):
        if exposure is None:raise ValueError('source T0 has no measured exposure evidence')
        value=dict(exposure)
        if epoch in evidence and evidence[epoch][0]!=value:raise ValueError('conflicting T0 exposure records')
        evidence[epoch]=(value,record)
    for epoch,detail in enumerate(source_report['epochs_detail'],source_report.get('start_epoch',0)+1):
        accept(epoch,detail.get('per_source_sample_exposures'),detail)
    registry=Path(source_plan.config.output_dir)/'registry.jsonl'
    if registry.exists():
        import fcntl
        with registry.open() as handle:
            fcntl.flock(handle,fcntl.LOCK_SH)
            for line in handle:
                row=json.loads(line)
                if row.get('run_id')==source_root.name and row.get('stage')==stage and row.get('event_type')=='epoch_complete':
                    if row['global_step']!=row['epoch']*steps:raise ValueError('source T0 epoch step mismatch')
                    accept(row['epoch'],row.get('source_sample_exposures'),row)
    if set(evidence)!=set(range(1,runner.config.epochs_per_stage+1)):
        raise ValueError('source T0 full exposure evidence missing')
    for epoch,(exposures,detail) in sorted(evidence.items()):
        append_event(Path(runner.config.output_dir)/'registry.jsonl',{
            'run_id':runner.config.run_id,'event_type':'epoch_complete','stage':stage,'epoch':epoch,
            'global_step':epoch*steps,'source_sample_exposures':exposures,
            'source_unique_samples':dict(detail.get('source_unique_samples',detail.get('per_source_unique_samples',{}))),
            'source_unique_patients':dict(detail.get('source_unique_patients',detail.get('per_source_unique_patients',{}))),
            'origin':'verified_T0_import','source_run':str(source_root),'source_report':str(source_root/'reports'/f'stage_{stage}.json')})
    # Publish the complete boundary only after all imported evidence is available.
    runner._save_recovery(ctx,runner.config.epochs_per_stage,runner.layout.complete(stage),complete=True)
