"""Re-evaluate one saved readout using cached dev only; no fitting or extraction."""
from common import *
from heads import evaluate
runtime();arm,method,stage=sys.argv[1:];assert arm in ARMS and method in ['B','R','S'] and stage in STAGES
X=feature_matrix(arm);theta=np.load(R/f'outputs/heads/{arm}/{stage}_{method}_head.npz')['theta'];metrics,_=evaluate(arm,stage,theta,X,method,None)
old=read(R/f'outputs/heads/{arm}/{stage}_{method}_metrics.json');assert metrics['details']==old['details']
print(json.dumps(metrics,ensure_ascii=False,indent=2))
