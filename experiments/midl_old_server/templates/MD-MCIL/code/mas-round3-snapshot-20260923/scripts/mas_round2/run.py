"""Immutable queue entry for compact full sequences or one-boundary source controls."""
import argparse,json,time,hashlib,shutil,os,sys
from pathlib import Path
import torch
from remcil.training.runner import ContinualRunner,RunPlan,StageContext,_write_json
from remcil.training.checkpoint import load_checkpoint,model_state_sha256,save_canonical_checkpoint
from remcil.training.optimizer import build_optimizer
from remcil.training.scheduler import build_scheduler
from remcil.training.provenance import git_state,environment
from remcil.methods.mas_compact import CompactMAS
from remcil.training.run_lock import exclusive_run

def verify_release(root):
    d=json.loads((root/'code_release.json').read_text());g=git_state()
    if g['dirty'] or g['commit']!=d['commit']:raise RuntimeError('execution snapshot changed')
    for name,h in d['files'].items():
        if hashlib.sha256(Path(name).read_bytes()).hexdigest()!=h:raise RuntimeError('frozen input changed '+name)
    return d

class CompactRunner(ContinualRunner):
    @exclusive_run
    def adopt(self,stage,path,state=None):
        self._admit();self.layout.prepare()
        original=RunPlan.from_json(self.study.parents[1]/'independent_runs/mas_mechanism_20260919/configs/M0_plan.json')
        for key in ('model_config','optimizer','epochs_per_stage','batch_size','base_data_order_seed','model_init_seed','head_init_seed','warmup_ratio','min_lr_ratio','drop_last'):
            if original.config.to_dict()[key]!=self.config.to_dict()[key]:raise ValueError('adoption config mismatch '+key)
        if original.spec.protocol_sha256!=self.spec.protocol_sha256:raise ValueError('adoption protocol mismatch')
        src=load_checkpoint(path,self.spec,expected_kind='resume',expected_stage=stage)
        if not src.consolidation_complete:raise RuntimeError('incomplete starting checkpoint')
        expected=json.loads((self.study/'initialization/source_hashes.json').read_text())[stage]['model_state_sha256']
        if src.model_state_sha256!=expected:raise RuntimeError('source model hash mismatch')
        if state is None:self.method.migrate(src.method_state)
        else:self.method.load_state_dict(state)
        model=src.model.to(self.device);optimizer=build_optimizer(model,self.config.optimizer);steps=src.scheduler_state['total_steps']//self.config.epochs_per_stage
        scheduler=build_scheduler(optimizer,self._scheduler_config(steps));src.restore_runtime(optimizer,scheduler)
        ctx=StageContext(self.spec,stage,self.spec.stage_index(stage),model,optimizer,scheduler,steps,self.config.epochs_per_stage,None,None,self.layout.root,self.device,lambda:self._estimation_loaders(stage))
        self._save_recovery(ctx,self.config.epochs_per_stage,self.layout.complete(stage),complete=True)
        save_canonical_checkpoint(str(self.layout.canonical(stage)),model=model,spec=self.spec,current_stage=stage,model_init_seed=self.config.model_init_seed,head_init_seed=self.config.head_init_seed,method_name=self.method.name,protocol_path=self.protocol_path,run_provenance=self._identity)
        _write_json(self.layout.root/('adoption_'+stage+'.json'),{'source':str(path),'model_state_sha256':src.model_state_sha256,'updates_here':0,'runtime_restored':True,'compact_components':self.method.components()})
    def run_stage(self,stage,*,allow_resume=True):
        if stage=='T0' and not self.layout.complete(stage).exists():
            self.adopt(stage,self.study_config['T0_complete'])
        return super().run_stage(stage,allow_resume=allow_resume)

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--study',type=Path,required=True);ap.add_argument('--variant',required=True);a=ap.parse_args();verify_release(a.study)
    cfg=json.loads((a.study/'suite.json').read_text());plan=RunPlan.from_json(a.study/'configs'/(a.variant+'.json'));m=CompactMAS(a.variant);r=CompactRunner(plan.spec,plan.config,plan.build_provider(),m,protocol_path=plan.protocol_path,data_config=plan.data);r.study=a.study;r.study_config=cfg
    start=time.monotonic()
    if a.variant.startswith('S-'):
        r._directory_lock=__import__('remcil.training.run_lock',fromlist=['RunDirectoryLock']).RunDirectoryLock(r.layout.root)
        with r._directory_lock:
            r._admit();r.layout.prepare();_write_json(r.layout.root/'provenance.json',r._identity);_write_json(r.layout.root/'environment.json',environment());_write_json(r.layout.root/'resolved_config.json',{'run':r.config.to_dict(),'method':m.describe(),'source_intervention':cfg['source_design']})
            if not r.layout.complete('T2').exists():
                state=torch.load(a.study/'initialization'/(a.variant+'.pt'),map_location='cpu',weights_only=False)
                r.adopt('T2',cfg['M0_T2_complete'],state)
            # History is imported for metric definitions, never trained here.
            for stage in ['T0','T1','T2']:
                for p in (Path(cfg['M0_root'])/'metrics').glob('*_'+stage+'_*'):
                    q=r.layout.root/'metrics'/p.name;q.parent.mkdir(exist_ok=True)
                    if not q.exists():shutil.copy2(p,q)
            try:
                result=r.run_stage('T3');assert result.optimizer_steps==6040;_write_json(r.layout.root/'run_manifest.json',{'run_id':a.variant,'method':m.describe(),'protocol_snapshot':plan.spec.to_dict(),'stage_anchors':{'T2':json.loads((a.study/'initialization/source_hashes.json').read_text())['T2']['model_state_sha256']},'stages':[result.to_dict()],'scope':'only T3 trained; T0-T2 metric history imported from M0'});_write_json(r.layout.root/'status.json',{'status':'COMPLETED','wall_seconds':time.monotonic()-start,'scope':'single_T3'})
            except Exception as e:
                _write_json(r.layout.root/'status.json',{'status':'FAILED','error':repr(e),'wall_seconds':time.monotonic()-start});raise
    else:
        result=r.run()
        assert [x.optimizer_steps for x in result.stages]==[9050,6040,6040,6040]
        assert result.stages[0].optimizer_steps_this_process==0
    _write_json(r.layout.root/'verification.json',{'status':'COMPLETED','variant':a.variant,'stages':['T3'] if a.variant.startswith('S-') else ['T0','T1','T2','T3'],'incremental_updates':6040 if a.variant.startswith('S-') else 18120,'T0_retrained':False})
if __name__=='__main__':main()
