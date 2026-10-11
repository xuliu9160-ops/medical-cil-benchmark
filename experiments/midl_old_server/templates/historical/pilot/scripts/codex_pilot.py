#!/usr/bin/env python3
"""Private preliminary Vanilla controller. Run only from the isolated snapshot."""
import os
for n in ["OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"]:os.environ.setdefault(n,"1")
import argparse, pathlib, sys, json, time, hashlib, dataclasses, subprocess, traceback
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/"src"))
import torch,numpy as np,pandas as pd
from remcil.pilot_support import *
from remcil.protocol import ProtocolSpec
from remcil.training.runner import RunConfig
from remcil.models.factory import build_initial_model
from remcil.models.config import model_config_from_dict
from remcil.training.optimizer import build_optimizer
from remcil.training.engine import mixed_train_step,compute_current_task_loss
from remcil.training.device import to_model
from remcil.data.batch import MixedStageBatch,collate_source_batch
from remcil.training.rng import capture_rng_state
from remcil.training.checkpoint import save_resume_checkpoint,load_checkpoint,model_state_sha256
from remcil.training.scheduler import build_scheduler
from remcil.training.config import SchedulerConfig

def setup(pilot):
    cfg=json.loads((pilot/"pilot_config.json").read_text())
    torch.set_num_threads(1);torch.set_num_interop_threads(1)
    return cfg

def prepare(cfg):
    os.nice(15)
    converter=load_converter(ROOT)
    if converter.PIPELINE_CODE_SHA256!=cfg["ct_pipeline_sha256"]:raise RuntimeError("Frozen converter hash mismatch")
    store=BindingStore(cfg);store.refresh(True);L=pathlib.Path(cfg["local_root"])
    frames={}
    for name in ["ctrate_t0_train","ctrate_t1_train","ctrate_t2_train","ctrate_t0_dev","ctrate_test"]:
        df=pd.read_parquet(pathlib.Path(cfg["manifest_dir"])/(name+".parquet"))
        frames[name]=df.loc[df.exclusion_reason.fillna("")==""].to_dict("records")
    # T0/T1 stragglers first so current-stage training can start; evaluation examples for gates next.
    tasks=[]
    for name in ["ctrate_t0_train","ctrate_t1_train"]:
        tasks.extend((name,r) for r in frames[name] if not store.get(r["reconstruction_id"]))
    for name in ["ctrate_t0_dev","ctrate_test"]:tasks.extend((name,r) for r in frames[name][:8])
    for name in ["ctrate_test","ctrate_t0_dev","ctrate_t2_train","ctrate_t0_train","ctrate_t1_train"]:
        tasks.extend((name,r) for r in frames[name])
    done=set();created=0;reused=0
    for cohort,r in tasks:
        rid=str(r["reconstruction_id"])
        if rid in done:continue
        rec=store.get(rid)
        if rec:reused+=1
        else:
            destination=converter.cache_path(L/"cache_ct",rid)
            source=pathlib.Path(cfg["roots"]["native_3d"])/r["raw_path"]
            if not source.is_file():raise RuntimeError("Raw CT absent; refusing cohort alteration")
            rec=converter.convert_one(source,destination)
            rec.update({"reconstruction_id":rid,"cohort":cohort,"processed_path":str(destination),
                        "raw_path":r["raw_path"],"utc":utc(),"writer":"codex_private_converter"})
            rec=json.loads(json.dumps(rec,default=converter._jsonable))
            append_json(L/"private_ct_journal.jsonl",rec)
            store.refresh(True);created+=1
        done.add(rid)
        if len(done)<30 or len(done)%25==0:
            state={"status":"PREPARING","utc":utc(),"accounted":len(done),"total":25692,
                   "private_converted":created,"reused_shared":reused,"cohort":cohort}
            atomic_json(L/"prepare_status.json",state);print(json.dumps(state),flush=True)
    atomic_json(L/"prepare_status.json",{"status":"COMPLETE","utc":utc(),"accounted":len(done),"private_converted":created,"reused_shared":reused})

def batch(provider,stage,n=2,split="train"):
    datasets=provider.train_datasets(stage) if split=="train" else {s:provider._dataset(s,stage,split,"evaluation") for s in provider.spec.source_names}
    return MixedStageBatch(tuple((s,collate_source_batch([ds[i] for i in range(n)])) for s,ds in datasets.items()))

def gates(cfg):
    torch.cuda.set_device(0)
    spec=ProtocolSpec.from_json(cfg["protocol_path"]);provider=PilotProvider(spec,cfg)
    conf=RunConfig.from_dict(cfg["run"])
    provider.preflight_quarantine()
    model=build_initial_model(conf.model_config,6,2027,2027).cuda(0)
    opt=build_optimizer(model,conf.optimizer)
    tiny=batch(provider,"T0",n=2)
    moved=to_model(model,tiny)
    current=compute_current_task_loss(model,moved,spec)
    for _,v in current.logits:v.retain_grad()
    current.total.backward()
    masking=[]
    for source,v in current.logits:
        m=moved.get(source).valid_label_mask[:,:6]
        masking.append(bool((v.grad[~m]==0).all()))
    groups={"tokenizer_2d":model.tokenizer_2d,"tokenizer_3d":model.tokenizer_3d,"backbone":model.backbone,"head":model.head}
    gradients={n:any(p.grad is not None and bool(torch.isfinite(p.grad).all()) and bool(p.grad.abs().sum()>0) for p in module.parameters()) for n,module in groups.items()}
    assert all(masking) and all(gradients.values())
    opt.zero_grad(set_to_none=True)
    losses=[];start=time.monotonic()
    for i in range(100):
        result=mixed_train_step(model,tiny,opt,spec,stage="T0")
        assert np.isfinite(result.loss) and result.num_backward==1 and result.num_optimizer_steps==1 and result.extra_loss is None
        losses.append(result.loss)
        if i%20==0:print(json.dumps({"gate":"tiny_and_100_step","step":i,"loss":result.loss}),flush=True)
    assert np.mean(losses[-10:]) < .7*np.mean(losses[:10]),"Real tiny-set loss did not decrease sufficiently"
    # Save/resume one real-data optimizer step, compare loss/parameters on same deterministic batch.
    scheduler=build_scheduler(opt,SchedulerConfig(total_steps=200,warmup_steps=0,min_lr_ratio=.1))
    path=pathlib.Path(cfg["local_root"])/"gates_resume.pt"
    save_resume_checkpoint(str(path),model=model,spec=spec,current_stage="T0",model_init_seed=2027,head_init_seed=2027,
       optimizer=opt,scheduler=scheduler,rng_state=capture_rng_state(),epoch=0,global_step=100,method_name="vanilla",method_state=None)
    r1=mixed_train_step(model,tiny,opt,spec,stage="T0");expected={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
    loaded=load_checkpoint(str(path),spec,expected_kind="resume")
    restored=loaded.model.cuda(0);opt2=build_optimizer(restored,conf.optimizer)
    scheduler2=build_scheduler(opt2,SchedulerConfig(total_steps=200,warmup_steps=0,min_lr_ratio=.1));loaded.restore_runtime(opt2,scheduler2)
    r2=mixed_train_step(restored,tiny,opt2,spec,stage="T0")
    delta=max(float((v.detach().cpu()-expected[k]).abs().max()) for k,v in restored.state_dict().items())
    assert delta<1e-6 and abs(r1.loss-r2.loss)<1e-6
    del model,opt,restored,opt2,loaded,expected,moved,current
    torch.cuda.empty_cache()
    # Actual requested global batch and all three masks/head sizes.
    from remcil.training.stage_transition import prepare_model_for_stage
    model=build_initial_model(conf.model_config,6,2027,2027).cuda(0)
    chain=[]
    for stage in spec.stage_names:
        old=model.head.linear.weight.detach().clone()
        prepare_model_for_stage(model,spec,stage)
        assert torch.equal(model.head.linear.weight[:old.shape[0]],old)
        model=model.cuda(0);opt=build_optimizer(model,conf.optimizer)
        mixed=batch(provider,stage,n=2)
        step=mixed_train_step(model,mixed,opt,spec,stage=stage)
        assert step.extra_loss is None and np.isfinite(step.loss)
        if stage != "T0": assert torch.equal(model.head.linear.weight[:old.shape[0]],old), "Unsupervised old head rows drifted"
        head=spec.cumulative_head_size(stage)
        # A real dev sample from both modalities goes through the repaired GPU collector.
        loaders={s:[collate_source_batch([provider._dataset(s,stage,"dev","evaluation")[0]])] for s in spec.source_names}
        pred=collect_stage_predictions(model,spec,loaders,stage)
        assert pred.head_size==head
        chain.append({"stage":stage,"head":head,"loss":step.loss,"eval_samples":{s:p.num_samples for s,p in pred}})
    # Before selecting this batch configuration, check it actually fits this GPU.
    model=build_initial_model(conf.model_config,6,2027,2027).cuda(0);opt=build_optimizer(model,conf.optimizer)
    datasets=provider.train_datasets("T0")
    full=MixedStageBatch(tuple((s,collate_source_batch([ds[i] for i in range(conf.batch_size[s])])) for s,ds in datasets.items()))
    large=mixed_train_step(model,full,opt,spec,stage="T0")
    assert np.isfinite(large.loss)
    state={"status":"PASS","utc":utc(),"head_chain":chain,"real_gradient_groups":gradients,"masked_gradients_zero":all(masking),
        "tiny_loss_first10":float(np.mean(losses[:10])),"tiny_loss_last10":float(np.mean(losses[-10:])),
        "resume_parameter_max_abs_difference":delta,"resume_loss_abs_difference":abs(r1.loss-r2.loss),
        "steps":100,"elapsed_seconds":time.monotonic()-start,"peak_vram_bytes":torch.cuda.max_memory_allocated(),
        "global_batch_fit":conf.batch_size,"source_pipeline":"real data; no placeholder evaluation","formal_gate_claim":False}
    atomic_json(pathlib.Path(cfg["pilot_root"])/"evidence"/"pilot_runtime_gates.json",state)
    print(json.dumps(state),flush=True)

def train(cfg):
    torch.cuda.set_device(0)
    check=json.loads((pathlib.Path(cfg["pilot_root"])/"evidence/pilot_runtime_gates.json").read_text())
    assert check["status"]=="PASS"
    root=pathlib.Path(cfg["run_root"]);root.mkdir(parents=True,exist_ok=True)
    spec=ProtocolSpec.from_json(cfg["protocol_path"]);conf=RunConfig.from_dict(cfg["run"]);provider=PilotProvider(spec,cfg)
    begin=time.monotonic()
    append_json(root/"registry.jsonl",{"utc":utc(),"event":"start","run_id":conf.run_id,"formal":False,"method":"vanilla",
      "config_sha256":digest(pathlib.Path(cfg["pilot_root"])/"pilot_config.json")})
    runner=PilotRunner(spec,conf,provider,LoggingVanilla(cfg),protocol_path=cfg["protocol_path"],pilot_config=cfg)
    result=runner.run(allow_resume=True)
    atomic_json(root/"run_result.json",result.to_dict())
    hashes={str(p.relative_to(root)):digest(p) for p in (root/"checkpoints").glob("*.pt")}
    atomic_json(root/"checkpoint_hashes.json",hashes)
    atomic_json(root/"status.json",{"status":"COMPLETE","utc":utc(),"wall_seconds":time.monotonic()-begin,"formal":False})
    append_json(root/"registry.jsonl",{"utc":utc(),"event":"complete","run_id":conf.run_id,"formal":False,"checkpoint_sha256":hashes})
    print("PILOT_COMPLETE",flush=True)

def main():
    parser=argparse.ArgumentParser();parser.add_argument("action",choices=["prepare","gates","train"]);parser.add_argument("--pilot-root",type=pathlib.Path,required=True)
    args=parser.parse_args();cfg=setup(args.pilot_root)
    try:globals()[args.action](cfg)
    except Exception as e:
        path=pathlib.Path(cfg["local_root"])/"prepare_status.json" if args.action=="prepare" else pathlib.Path(cfg["run_root"])/"status.json"
        atomic_json(path,{"status":"FAILED","action":args.action,"utc":utc(),"error":str(e),"traceback":traceback.format_exc()})
        raise
if __name__=="__main__":main()
