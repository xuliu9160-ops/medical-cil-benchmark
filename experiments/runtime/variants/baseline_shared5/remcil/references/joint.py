"""Budget-matched offline reference using the unchanged shared model/loss/evaluator."""
from __future__ import annotations
import argparse
import dataclasses
import hashlib
import json
import logging
import math
import os
import statistics
import sys
import time
from pathlib import Path
import torch
from remcil.references.joint_data import joint_datasets, JointStream
from remcil.models.factory import build_initial_model
from remcil.training.runner import RunPlan, _write_json
from remcil.training.runtime import configure_runtime
from remcil.training.engine import mixed_train_epoch
from remcil.training.optimizer import build_optimizer
from remcil.training.config import SchedulerConfig
from remcil.training.scheduler import build_scheduler
from remcil.training.checkpoint import save_resume_checkpoint, save_canonical_checkpoint, load_checkpoint, model_state_sha256
from remcil.training.rng import capture_rng_state
from remcil.training.run_lock import RunDirectoryLock
from remcil.training.provenance import append_event, git_state
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.evaluation.artifacts import save_predictions

LOG=logging.getLogger(__name__)

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def extension_decision(curve,threshold):
    """Dev-only predeclared signal: recent two-check mean improves >= threshold.

    Require the current point to be within threshold of the best dev value;
    an already deteriorating fit is not evidence for extending the budget.
    """
    vals=[r['dev_mAP'] for r in curve]
    if len(vals)<4:return False
    gain=statistics.mean(vals[-2:])-statistics.mean(vals[-4:-2])
    return gain>=threshold and vals[-1]>=max(vals)-threshold


def metric_summary(spec,stage,predictions,details):
    result=evaluate_stage(spec,stage,predictions,history=None).to_dict()
    detail={(r['source'],r['class_id']):r for r in details}
    aucs=[]
    for c in spec.seen_class_indices(stage):
        sources=spec.sources_supervising(spec.global_classes[c])
        values=[detail[s,c]['AUROC'] for s in sources]
        if any(v is None for v in values):raise ValueError('required-source AUROC undefined')
        aucs.append(statistics.mean(values))
    new=spec.introduced_class_indices(stage);old=tuple(c for c in spec.seen_class_indices(stage) if c not in new)
    result.update(cumulative_auroc=statistics.mean(aucs),
        old_auroc=statistics.mean(aucs[i] for i in old) if old else None,
        new_auroc=statistics.mean(aucs[i] for i in new),average_forgetting=None,BWT=None,
        reference_type='static_joint_original_supervision',evaluation_scope_stage=stage)
    return result


class JointRunner:
    def __init__(self,path):
        self.path=Path(path).resolve();self.config=json.loads(self.path.read_text())
        self.plan=RunPlan.from_json(self.config['original_plan'])
        self.spec=self.plan.spec;self.stage=self.spec.stage_names[-1]
        self.root=Path(self.config['run_root']);self.run_id=self.config['run_id']
        self.budget=self.config['matched_steps'];self.interval=self.config['validation_interval']
        self.state={'curve':[],'source_exposures':{s:0 for s in self.spec.source_names},
            'extension_enabled':None,'extra_best':None,'extra_no_improvement':0,
            'training_finished':False,'wall_seconds':0.,'resume_count':0}

    def progress(self,event,**kw):
        record={'run_id':self.run_id,'method':'joint','run_tier':self.config['run_tier'],
            'event_type':event,'status':'COMPLETED' if event=='completed' else 'RUNNING',
            'global_step':self.scheduler.current_step if hasattr(self,'scheduler') else 0,**kw}
        _write_json(self.root/'status.json',record)
        append_event(self.root.parent/'registry.jsonl',record)
        LOG.info('%s',json.dumps(record))

    def snapshot(self,name,resume=True):
        kwargs=dict(model=self.model,spec=self.spec,current_stage=self.stage,
            model_init_seed=self.plan.config.model_init_seed,head_init_seed=self.plan.config.head_init_seed,
            method_name='joint',protocol_path=self.plan.protocol_path,run_provenance=self.identity)
        path=self.root/'checkpoints'/name
        if resume:
            save_resume_checkpoint(path,**kwargs,optimizer=self.optimizer,scheduler=self.scheduler,
                epoch=self.scheduler.current_step//self.stream.steps_per_epoch,
                global_step=self.scheduler.current_step,rng_state=capture_rng_state(),method_state=self.state,
                consolidation_complete=self.state['training_finished'])
        else:save_canonical_checkpoint(path,**kwargs)
        return path

    def evaluate(self,split,label):
        loaders=self.provider.dev_loaders(self.stage) if split=='dev' else self.provider.eval_loaders(self.stage)
        predictions=collect_stage_predictions(self.model,self.spec,loaders,self.stage)
        details=save_predictions(predictions,self.spec,self.root/'predictions'/f'{split}_{label}.parquet',split)
        summary=metric_summary(self.spec,self.stage,predictions,details)
        summary.update(checkpoint_label=label,global_step=self.scheduler.current_step,
            model_state_sha256=model_state_sha256(self.model.state_dict()))
        _write_json(self.root/'metrics'/f'{split}_{label}_per_class.json',details)
        _write_json(self.root/'metrics'/f'{split}_{label}_summary.json',summary)
        return summary

    def run(self,resume=False,stop_after=None):
        with RunDirectoryLock(self.root):return self._run(resume,stop_after)

    def _run(self,resume,stop_after):
        cfg=self.config
        freeze=json.loads(Path(cfg['freeze']).read_text())
        git=git_state()
        if git['dirty'] or git['commit']!=freeze['git_commit']:raise ValueError('code differs from frozen Joint release')
        for path,digest in freeze['files'].items():
            if sha(path)!=digest:raise ValueError(f'frozen Joint file changed: {path}')
        if stop_after is not None and cfg['run_tier']!='qualification':raise ValueError('stop-after is qualification-only')
        if self.root.exists() and any(self.root.iterdir()) and not resume:raise ValueError('existing run requires explicit resume')
        if resume and (self.root/'status.json').exists() and json.loads((self.root/'status.json').read_text())['status']=='COMPLETED':
            raise ValueError('completed reference is immutable')
        self.root.mkdir(parents=True,exist_ok=True)
        self.identity={'run_id':self.run_id,'reference_type':'joint_original_supervision',
            'git':git,'config_sha256':sha(self.path),'freeze_sha256':sha(cfg['freeze']),
            'protocol_sha256':self.spec.protocol_sha256,'union_manifest_sha256':cfg['union_manifest_sha256'],
            'original_cil_plan':cfg['original_plan'],'initialization':'scratch','pretrained_weights':None}
        if resume and json.loads((self.root/'provenance.json').read_text())!=self.identity:raise ValueError('resume identity mismatch')
        _write_json(self.root/'provenance.json',self.identity);_write_json(self.root/'resolved_config.json',cfg)
        if os.environ.get('CUDA_VISIBLE_DEVICES') not in cfg.get('allowed_gpus',[str(cfg['gpu'])]):raise ValueError('device differs from frozen Joint assignment')
        runtime=dataclasses.replace(self.plan.config,run_tier=cfg['run_tier'])
        configure_runtime(runtime)
        self.provider,self.datasets=joint_datasets(self.plan)
        for source,ds in self.datasets.items():
            if ds.manifest_sha256!=cfg['union_manifest_sha256'][source]:raise ValueError('joint sample/mask union drift')
        self.stream=JointStream(self.spec,self.datasets,self.plan.config.batch_size,self.plan.config.base_data_order_seed)
        device=torch.device(self.plan.config.device)
        saved=None
        if resume:
            saved=load_checkpoint(self.root/'checkpoints/resume.pt',self.spec,expected_kind='resume')
            if saved.method_name!='joint' or saved.run_provenance!=self.identity:raise ValueError('wrong resume reference')
            self.model=saved.model.to(device);self.state=saved.method_state
            self.state['resume_count']+=1
        else:
            self.model=build_initial_model(self.plan.config.model_config,len(self.spec.global_classes),
                self.plan.config.model_init_seed,self.plan.config.head_init_seed).to(device)
        self.optimizer=build_optimizer(self.model,self.plan.config.optimizer)
        self.scheduler=build_scheduler(self.optimizer,SchedulerConfig(self.budget,int(self.budget*self.plan.config.warmup_ratio),self.plan.config.min_lr_ratio))
        if saved:
            saved.restore_runtime(self.optimizer,self.scheduler)
            if self.state['source_exposures']!=self.stream.exposure(0,self.scheduler.current_step):raise ValueError('resume exposure/cursor mismatch')
            del saved
        else:
            self.snapshot('initial.pt',resume=False)
            _write_json(self.root/'initialization.json',{'policy':'scratch','pretrained_weights':None,
                'model_init_seed':self.plan.config.model_init_seed,'head_init_seed':self.plan.config.head_init_seed,
                'initial_head_size':len(self.spec.global_classes),'initial_state_sha256':model_state_sha256(self.model.state_dict()),
                'body_state_sha256':model_state_sha256({k:v for k,v in self.model.state_dict().items() if not k.startswith('head.')}),
                'global_classes':list(self.spec.global_classes)})
            import platform
            _write_json(self.root/'environment.json',{'python':sys.version,'pytorch':torch.__version__,'cuda':torch.version.cuda,
                'cudnn':torch.backends.cudnn.version(),'gpu':torch.cuda.get_device_name() if device.type=='cuda' else None,
                'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'amp':False,
                'deterministic_algorithms':torch.are_deterministic_algorithms_enabled(),'command':sys.argv,'pid':os.getpid(),
                'hostname':platform.node(),'cwd':str(Path.cwd()),'float32_matmul_precision':torch.get_float32_matmul_precision()})
        if device.type=='cuda':torch.cuda.reset_peak_memory_stats()
        start_wall=time.monotonic();prior_wall=self.state['wall_seconds']
        self.progress('resumed' if resume else 'started',resume_count=self.state['resume_count'])
        while not self.state['training_finished']:
            start=self.scheduler.current_step
            ceiling=self.budget if start<self.budget else cfg['max_steps']
            end=min(((start//self.interval)+1)*self.interval,ceiling)
            if end<=start:raise ValueError('non-progressing Joint budget')
            lr_start=self.scheduler.get_last_lr()[0];block_start=time.monotonic()
            def measured_batches():
                for batch in self.stream.segment(start,end):
                    if self.scheduler.current_step%100==0:self.progress('training',target_step=end)
                    yield batch
            # No CIL stage guard: every sample was independently encoded and
            # verified under its ORIGINAL stage, not under the last stage.
            summary=mixed_train_epoch(self.model,measured_batches(),self.optimizer,self.spec,scheduler=self.scheduler)
            expected=self.stream.exposure(start,end)
            if dict(summary.per_source_sample_exposures)!=expected:raise ValueError('measured exposure mismatch')
            assert summary.num_optimizer_steps==end-start and summary.extra_loss_mean is None
            for s,n in expected.items():self.state['source_exposures'][s]+=n
            validation=self.evaluate('dev',f'step_{end:06d}')
            row={'start_step':start,'step':end,'train_loss':summary.current_loss_mean,
                'source_losses':dict(summary.per_source_loss_mean),'source_exposures':expected,
                'cumulative_source_exposures':dict(self.state['source_exposures']),
                'dev_mAP':validation['cumulative_mauprc'],'dev_AUROC':validation['cumulative_auroc'],
                'lr_start':lr_start,'lr_end':self.scheduler.get_last_lr()[0],
                'wall_seconds':time.monotonic()-block_start,'total_valid_labels':summary.total_valid_labels}
            self.state['curve'].append(row)
            if end==self.budget:
                enabled=cfg['max_steps']>self.budget and extension_decision(self.state['curve'],cfg['extension']['trigger_dev_map_gain'])
                self.state['extension_enabled']=enabled
                self.snapshot('matched.pt',resume=False)
                _write_json(self.root/'reports/extension_decision.json',{'enabled':enabled,'matched_step':end,
                    'rule':cfg['extension'],'curve_used':self.state['curve'][-4:], 'uses_test':False})
                if not enabled:self.state['training_finished']=True
            elif end>self.budget:
                value=row['dev_mAP'];best=self.state['extra_best']
                if best is None or value>best['dev_mAP']:
                    significant=best is None or value-best['dev_mAP']>=cfg['extension']['min_improvement']
                    self.state['extra_best']={'step':end,'dev_mAP':value}
                    self.snapshot('extra_best.pt',resume=False)
                    self.state['extra_no_improvement']=0 if significant else self.state['extra_no_improvement']+1
                else:self.state['extra_no_improvement']+=1
                if end>=cfg['max_steps'] or self.state['extra_no_improvement']>=cfg['extension']['patience']:
                    self.state['training_finished']=True
            self.state['wall_seconds']=prior_wall+time.monotonic()-start_wall
            self.snapshot('resume.pt')
            if end==self.budget:self.snapshot('matched_resume.pt')
            self.progress('validation_complete',**row,extension_enabled=self.state['extension_enabled'])
            _write_json(self.root/'reports/curves.json',self.state['curve'])
            if stop_after is not None and end>=stop_after:return {'status':'QUALIFICATION_STOP','step':end}
        self.snapshot('complete.pt')
        self.snapshot('terminal.pt',resume=False)
        self.provider.assert_quarantine_within_budget()
        if self.provider.has_placeholders():raise ValueError('placeholder image used')
        trained_steps=self.scheduler.current_step
        results={}
        # Test is first opened after every training/extension/selection decision.
        for label in ['matched']+(['extra_best'] if self.state['extra_best'] else []):
            loaded=load_checkpoint(self.root/'checkpoints'/f'{label}.pt',self.spec,expected_kind='canonical')
            self.model.load_state_dict(loaded.model.state_dict());model_hash=loaded.model_state_sha256;del loaded
            result=self.evaluate('test',label)
            result['checkpoint_updates']=self.budget if label=='matched' else self.state['extra_best']['step']
            result['total_run_updates']=trained_steps
            result['global_step']=result['checkpoint_updates']
            assert result['model_state_sha256']==model_hash
            _write_json(self.root/'metrics'/f'test_{label}_summary.json',result)
            results[label]=result
        # Read complete recovery state once, verify the terminal budget and state.
        loaded=load_checkpoint(self.root/'checkpoints/complete.pt',self.spec,expected_kind='resume')
        assert loaded.global_step==trained_steps and loaded.method_state['training_finished']
        assert loaded.method_state['source_exposures']==self.stream.exposure(0,trained_steps)
        del loaded
        _write_json(self.root/'reports/results.json',results)
        self.progress('completed',matched_updates=self.budget,total_updates=trained_steps,
            source_exposures=self.state['source_exposures'],effective_passes={s:n/len(self.datasets[s]) for s,n in self.state['source_exposures'].items()},
            matched_source_exposures=self.stream.exposure(0,self.budget),resume_count=self.state['resume_count'],
            wall_seconds=prior_wall+time.monotonic()-start_wall,
            peak_vram_bytes=torch.cuda.max_memory_allocated() if device.type=='cuda' else None,
            matched_mAP=results['matched']['cumulative_mauprc'],extra_mAP=results.get('extra_best',{}).get('cumulative_mauprc'))
        return results


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--config',required=True);parser.add_argument('--resume',action='store_true')
    parser.add_argument('--stop-after',type=int);args=parser.parse_args()
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s')
    runner=JointRunner(args.config)
    try:runner.run(args.resume,args.stop_after)
    except Exception as e:
        if runner.root.exists():
            append_event(runner.root.parent/'registry.jsonl',{'run_id':runner.run_id,'method':'joint','event_type':'failed','error':repr(e)})
        raise

if __name__=='__main__':main()
