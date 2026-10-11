"""Isolated preliminary-run bridge. No writes to the shared project or data."""
from __future__ import annotations
import dataclasses, hashlib, importlib.util, json, os, time, datetime
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from remcil.data.manifest_dataset import ManifestSourceDataset, Radiograph2DLoader, Volume3DLoader, decode_radiograph_uint8
from remcil.data.labels import encode_sample_labels
from remcil.training.manifest_provider import ManifestDataProvider
from remcil.training.runner import ContinualRunner as Runner
from remcil.methods.vanilla import Vanilla
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.evaluation.auroc import compute_per_class_auroc
from remcil.evaluation.average_precision import compute_per_class_ap

def utc(): return datetime.datetime.now(datetime.timezone.utc).isoformat()
def digest(path):
    h=hashlib.sha256()
    with open(path,"rb") as f:
        for b in iter(lambda:f.read(4*1024*1024),b""): h.update(b)
    return h.hexdigest()
def atomic_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_name(path.name+f".{os.getpid()}.partial")
    with tmp.open("w") as f:
        json.dump(payload,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n");f.flush();os.fsync(f.fileno())
    os.replace(tmp,path)
def append_json(path,payload):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    data=(json.dumps(payload,ensure_ascii=False,allow_nan=False)+"\n").encode()
    fd=os.open(path,os.O_WRONLY|os.O_CREAT|os.O_APPEND,0o600)
    try: os.write(fd,data)
    finally:os.close(fd)
def anonymous(source,value):
    return hashlib.sha256(("MD-MCIL-pilot-v1:"+source+":"+str(value)).encode()).hexdigest()
def load_converter(code):
    path=Path(code)/"scripts/wp7_convert_ct.py"
    spec=importlib.util.spec_from_file_location("codex_pinned_ct_converter",path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

class BindingStore:
    """Consume only complete records of the pinned pixel pipeline; never write shared cache."""
    def __init__(self,cfg):
        self.cfg=cfg;self.records={};self.offsets={};self.last_refresh=0
        self.sources=[(Path(cfg["shared_ct_journal"]),Path(cfg["shared_ct_cache"])),
                      (Path(cfg["local_root"])/"private_ct_journal.jsonl",Path(cfg["local_root"])/"cache_ct")]
    def refresh(self,force=False):
        if not force and time.monotonic()-self.last_refresh<1:return
        for journal,root in self.sources:
            if not journal.exists():continue
            offset=self.offsets.get(str(journal),0)
            with journal.open("rb") as f:f.seek(offset);blob=f.read()
            end=blob.rfind(b"\n")+1
            if not end:continue
            for line in blob[:end].splitlines():
                if not line:continue
                rec=json.loads(line)
                if rec.get("pipeline_code_sha256")!=self.cfg["ct_pipeline_sha256"]:
                    raise RuntimeError("CT journal pipeline changed; refusing mixed preprocessing")
                path=Path(rec["processed_path"])
                if not path.is_absolute():path=root/path
                rec={**rec,"resolved_path":str(path)}
                self.records[str(rec["reconstruction_id"])]=rec
            self.offsets[str(journal)]=offset+end
        self.last_refresh=time.monotonic()
    def get(self,rid,wait=False):
        start=time.monotonic()
        while True:
            self.refresh()
            rec=self.records.get(str(rid))
            if rec and Path(rec["resolved_path"]).is_file():return rec
            if not wait:return None
            status=Path(self.cfg["local_root"])/"prepare_status.json"
            if status.exists():
                state=json.loads(status.read_text())
                if state.get("status")=="FAILED":raise RuntimeError("Private CT preparation failed: "+state.get("error",""))
            if time.monotonic()-start>self.cfg.get("data_wait_timeout_seconds",43200):
                raise TimeoutError("Timed out waiting for verified CT cache")
            time.sleep(2)

class BoundVolumeLoader:
    """Bind the same immutable manifest row to a verified cache at consumption time."""
    def __init__(self,store,cfg):
        self.store=store;self.cfg=cfg
        self.loader=Volume3DLoader(shape=(112,112,112),cache_root=Path("/"),allow_missing=False)
        self.recorded=set();self.ledger=None;self.cohort=""
    def __call__(self,root,row):
        rec=self.store.get(row.reconstruction_id,wait=True)
        bound=dataclasses.replace(row,processed_path=rec["resolved_path"],processed_checksum=rec["processed_checksum"])
        x=self.loader(root,bound)
        if row.reconstruction_id not in self.recorded:
            append_json(Path(self.cfg["local_root"])/"consumed_ct_bindings.jsonl",
              {"utc":utc(),"sample_id":anonymous("native_3d",row.sample_key),"path":rec["resolved_path"],
               "checksum":rec["processed_checksum"],"pipeline_code_sha256":rec["pipeline_code_sha256"]})
            self.recorded.add(row.reconstruction_id)
        return x
    def describe(self):return {"kind":"verified_body_iso_binding","waits_for_conversion":True,"placeholder":False,
                              "ct_pipeline_sha256":self.cfg["ct_pipeline_sha256"]}

class PrivateRadiographLoader:
    """Exact frozen JPEG decoder, with a private uint8 cache; shared JPEGs remain read-only."""
    def __init__(self,cfg):
        self.cfg=cfg;self.base=Radiograph2DLoader(size=224)
        self.cache=Path(cfg["local_root"])/"cache_2d";self.recorded=set();self.ledger=None;self.cohort=""
    def __call__(self,root,row):
        path=self.cache/(anonymous("native_2d",row.sample_key)+".npy")
        if path.exists():array=np.load(path,allow_pickle=False)
        else:
            array=decode_radiograph_uint8(Path(root)/row.raw_path,224)
            if array.dtype!=np.uint8 or array.shape!=(224,224):raise RuntimeError("Invalid CXR decoder output")
            tmp=path.with_name(path.name+f".{os.getpid()}.partial")
            with tmp.open("wb") as f:np.save(f,array,allow_pickle=False)
            os.replace(tmp,path)
        if row.sample_key not in self.recorded:
            append_json(Path(self.cfg["local_root"])/"consumed_2d_bindings.jsonl",
              {"utc":utc(),"sample_id":anonymous("native_2d",row.sample_key),"path":str(path),
               "checksum":digest(path),"preprocessing_code_sha256":self.cfg["cxr_decoder_sha256"]})
            self.recorded.add(row.sample_key)
        return self.base._normalise(array)
    def describe(self):return {"kind":"private_frozen_letterbox_uint8_cache","mean":0.5,"std":0.25,
                               "cache_root":str(self.cache),"preprocessing_code_sha256":self.cfg["cxr_decoder_sha256"]}

class MissingInputMaskedDataset:
    """Preserve original train row/order, but give a known unreadable image exactly zero supervision."""
    def __init__(self,base,cfg):
        self.base=base;self.cfg=cfg;self.rows=base.rows
        self.missing={i for i,r in enumerate(self.rows) if base.split=="train" and
                      base.source.name=="native_2d" and r.qc_status=="file_absent" and
                      not (base.root/r.raw_path).is_file()}
        if len(self.missing)/len(self.rows)>0.005:raise RuntimeError("Approved train quarantine ceiling exceeded")
        positives={};lost={}
        for i,r in enumerate(self.rows):
            for c in r.positive_classes:
                positives[c]=positives.get(c,0)+1
                if i in self.missing:lost[c]=lost.get(c,0)+1
        if any(n/positives[c]>0.02 for c,n in lost.items()):raise RuntimeError("Per-class missing-positive budget exceeded")
    def __len__(self):return len(self.base)
    def __getattr__(self,n):return getattr(self.base,n)
    def __getitem__(self,i):
        if i not in self.missing:return self.base[i]
        r=self.rows[i];encoded=encode_sample_labels(self.base.spec,self.base.stage,self.base.source,r.observations)
        return {"x":torch.zeros((1,224,224)),"target":encoded.target,"valid_label_mask":torch.zeros_like(encoded.valid_label_mask),
                "sample_id":r.sample_key,"patient_id":r.patient_id,"study_id":r.study_id,
                "source":self.base.source.name,"source_stage":self.base.stage.name,"split":"train"}
    def describe(self):return {**self.base.describe(),"unreadable_train_rows_zero_supervision":len(self.missing)}

class PilotProvider(ManifestDataProvider):
    def __init__(self,spec,cfg):
        super().__init__(spec,Path(cfg["manifest_dir"]),{k:Path(v) for k,v in cfg["roots"].items()},
                         volume_cache_dir=Path(cfg["shared_ct_cache"]),allow_missing_volumes=False,
                         eval_batch_size=8,test_cohort="silver",preprocessing_id="codex_preliminary_binding_v1")
        self.cfg=cfg;self.store=BindingStore(cfg)
        self.loaders={"native_2d":PrivateRadiographLoader(cfg),"native_3d":BoundVolumeLoader(self.store,cfg)}
    def train_datasets(self,stage):
        return {n:MissingInputMaskedDataset(ds,self.cfg) for n,ds in super().train_datasets(stage).items()}
    def is_formal_run_ready(self):
        # This provider is preliminary by construction, regardless of cache completion.
        return False, ["Isolated pilot uses logged runtime cache bindings; formal processed release has not been accepted."]
    def describe(self):
        return {**super().describe(),"formal_run_ready":False,"pilot_only":True,"dynamic_cache_binding_is_logged":True}

class LoggingVanilla(Vanilla):
    def __init__(self,cfg):super().__init__();self.cfg=cfg;self.ctx=None;self.steps=0;self.started=time.monotonic()
    def on_stage_start(self,ctx):
        self.ctx=ctx;self.steps=ctx.scheduler.current_step
        atomic_json(Path(self.cfg["run_root"])/"status.json",{"status":"TRAINING","stage":ctx.stage,"utc":utc(),"step":self.steps})
    def post_step(self,model,current):
        self.steps+=1
        if self.steps==1 or self.steps%25==0:
            rec={"utc":utc(),"stage":self.ctx.stage,"step":self.steps,"epoch":(self.steps-1)//self.ctx.steps_per_epoch,
                 "current_loss":current.detached_total,"sources":{r.source:{"loss":r.loss,"valid_labels":r.num_valid_labels} for r in current.per_source},
                 "extra_loss":None,"global_batch":sum(r.batch_size for r in current.per_source),
                 "peak_vram_bytes":torch.cuda.max_memory_allocated()}
            append_json(Path(self.cfg["run_root"])/"train_steps.jsonl",rec)
            atomic_json(Path(self.cfg["run_root"])/"status.json",{"status":"TRAINING",**rec})
            print(json.dumps(rec),flush=True)
    def on_epoch_end(self,ctx,epoch):
        append_json(Path(self.cfg["run_root"])/"events.jsonl",{"utc":utc(),"event":"epoch_complete","stage":ctx.stage,"epoch":epoch})
    def on_stage_end(self,ctx):
        append_json(Path(self.cfg["run_root"])/"events.jsonl",{"utc":utc(),"event":"stage_training_complete","stage":ctx.stage})

class PilotRunner(Runner):
    def __init__(self,*args,pilot_config,**kwargs):super().__init__(*args,**kwargs);self.pilot_config=pilot_config
    def _evaluation(self,model,stage,split):
        cfg=self.pilot_config
        atomic_json(Path(cfg["run_root"])/"status.json",{"status":"EVALUATING","stage":stage,"split":split,"utc":utc()})
        loaders=self.provider.eval_loaders(stage) if split=="test" else self.provider.dev_loaders(stage)
        pred=collect_stage_predictions(model,self.spec,loaders,stage)
        history=self._history if split=="test" else self._dev_history
        report=evaluate_stage(self.spec,stage,pred,history=history);history.append(report.history_entry())
        rows=[];supports=[]
        for source,p in pred:
            aps=compute_per_class_ap(p.scores,p.targets,p.valid_label_mask)
            aucs=compute_per_class_auroc(p.scores,p.targets,p.valid_label_mask)
            for ap,auc in zip(aps,aucs):
                supports.append({"stage":stage,"split":split,"source":source,"class_id":ap.class_index,
                  "class_name":self.spec.global_classes[ap.class_index],"AP":ap.average_precision if ap.defined else None,
                  "AUROC":auc.auroc if auc.defined else None,"positive":ap.num_positive,"negative":ap.num_negative,
                  "AP_defined":ap.defined,"AUROC_defined":auc.defined})
            for i in range(p.num_samples):
                rows.append({"sample_id":anonymous(source,p.provenance.sample_id[i]),
                  "patient_id":anonymous(source,p.provenance.patient_id[i]),"source":source,"stage":stage,"split":split,
                  "class_ids":list(range(p.head_size)),"logits":p.scores[i].tolist(),"probabilities":p.scores[i].sigmoid().tolist(),
                  "targets":p.targets[i].tolist(),"valid_masks":p.valid_label_mask[i].tolist()})
        directory=Path(cfg["run_root"])/"predictions";directory.mkdir(exist_ok=True)
        path=directory/f"{split}_{stage}.parquet";tmp=path.with_suffix(".parquet.partial")
        pd.DataFrame(rows).to_parquet(tmp,index=False);os.replace(tmp,path)
        atomic_json(Path(cfg["run_root"])/"metrics"/f"{split}_{stage}_per_class.json",supports)
        atomic_json(Path(cfg["run_root"])/"metrics"/f"{split}_{stage}_summary.json",
                    {**report.to_dict(),"prediction_sha256":digest(path),"formal":False})
        print(json.dumps({"utc":utc(),"event":"evaluation_complete","split":split,"stage":stage,**report.to_dict()}),flush=True)
        return report
    def _evaluate(self,model,stage):return self._evaluation(model,stage,"test")
    def _evaluate_dev(self,model,stage):return self._evaluation(model,stage,"dev")
