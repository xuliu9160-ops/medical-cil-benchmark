"""Offline dev-only verification of an existing final 9,050-step checkpoint."""
import sys,pathlib,json
R=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(R/'code/src'));sys.path.insert(0,str(R/'scripts'))
import torch,numpy as np
from remcil.training.runner import RunPlan
from remcil.training.checkpoint import load_checkpoint
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.artifacts import save_predictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.training.runtime import configure_runtime
arm=sys.argv[1];assert arm in ['scratch','dino'];p=RunPlan.from_json(R/f'configs/{arm}.json');configure_runtime(p.config)
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.mha.set_fastpath_enabled(False)
out=R/'outputs/t0'/arm;loaded=load_checkpoint(out/'complete.pt',p.spec);assert loaded.global_step==9050 and loaded.epoch==10
provider=p.build_provider();original=provider._rows
def guarded(name):
 assert name in ['mimic_t0_dev','ctrate_t0_dev'];return original(name)
provider._rows=guarded
pred=collect_stage_predictions(loaded.model.cuda(),p.spec,provider.dev_loaders('T0'),'T0')
details=save_predictions(pred,p.spec,out/'dev_predictions_recheck.parquet','dev')
report=evaluate_stage(p.spec,'T0',pred)
(out/'dev_recheck_per_class.json').write_text(json.dumps(details,indent=2));(out/'dev_recheck_summary.json').write_text(json.dumps(report.to_dict(),indent=2))
print('DEV_RECHECK_DONE',out)
