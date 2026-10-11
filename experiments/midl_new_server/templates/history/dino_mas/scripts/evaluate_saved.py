"""Read-only status by default; explicit dev reevaluation of an existing checkpoint."""
from common import *
if len(sys.argv)==1 or sys.argv[1]=='status':
 print(json.dumps(read(N/'completion.json'),ensure_ascii=False,indent=2));sys.exit(0)
stage=sys.argv[1];assert stage in STAGES
runtime();verify_freeze();p=plan();v=p.build_provider();path=N/f'outputs/D-MAS/checkpoints/canonical_{stage}.pt';q=load_checkpoint(path,p.spec);assert q.run_provenance['freeze_sha256']==sha(N/'freeze.json')
device='cuda:0' if os.environ.get('CUDA_VISIBLE_DEVICES') else 'cpu';m=q.model.to(device)
from remcil.evaluation.predictions import collect_stage_predictions
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc
pred=collect_stage_predictions(m,p.spec,v.dev_loaders(stage),stage);details=[]
for source,z in pred.items:
 ap=compute_per_class_ap(z.scores,z.targets,z.valid_label_mask);auc=compute_per_class_auroc(z.scores,z.targets,z.valid_label_mask)
 for a,u in zip(ap,auc):details.append(dict(source=source,class_id=a.class_index,AP=a.average_precision if a.defined else None,AUROC=u.auroc if u.defined else None,positive=a.num_positive,negative=a.num_negative,AP_undefined_reason=a.undefined_reason,AUROC_undefined_reason=u.undefined_reason))
new=metrics(details,stage);old=read(N/f'outputs/metrics/{stage}.json');print(json.dumps(dict(stage=stage,read_only=True,checkpoint=str(path),macro=new['macro'],delta={k:new['macro'][k]-old['macro'][k] for k in ['AP','AUROC']}),indent=2))
