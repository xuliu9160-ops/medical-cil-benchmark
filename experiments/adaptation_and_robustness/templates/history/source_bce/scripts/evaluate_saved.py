"""Read-only dev evaluation from existing D-BS features and heads; never fits."""
from common import *
if sys.argv[1:] and sys.argv[1]=='status':
 print(json.dumps(read(OUTPUT_ROOT/'completion.json'),ensure_ascii=False,indent=2));sys.exit(0)
stage=sys.argv[1] if len(sys.argv)>1 else 'T3';assert stage in STAGES
f=read(OUTPUT_ROOT/'freeze.json');assert sha(SOURCE_ROOT/'outputs/features/dino/features.npy')==f['source_asset_sha256']['outputs/features/dino/features.npy']
theta=np.load(OUTPUT_ROOT/f'outputs/heads/{stage}_head.npz')['theta'];m,sc=evaluate(theta,features(),stage);delta=verify_metrics(m,read(OUTPUT_ROOT/f'outputs/metrics/{stage}.json'))
old=np.load(OUTPUT_ROOT/f'outputs/scores/{stage}_dev.npz');assert all(np.allclose(sc[s],old[s],atol=1e-12,rtol=1e-12) for s in SOURCES)
print(json.dumps(dict(stage=stage,macro=m['macro'],per_source=m['per_source'],max_metric_difference=delta,read_only=True),ensure_ascii=False,indent=2))
