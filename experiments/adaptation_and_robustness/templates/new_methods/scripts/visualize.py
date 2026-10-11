import os,sys,json
from pathlib import Path
import numpy as np
METHODS=['AdaptFormer64_seqFT','P2L_CA','L2P','MULTI_LANE','FT_matched','MAS_matched_lambda1']
SOURCES=['native_2d','native_3d']
def figures(ends,ret,seeds,dst):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
 for pid in ['ordinary4','ordinary3','exposure4','shared5']:
  fig,axes=plt.subplots(1,3,figsize=(14,4));items=[x for x in ends if x['protocol']==pid and x['split']=='test'];present=[m for m in METHODS if any(x['method']==m for x in items)]
  for ax,key in zip(axes,['mAP','native_2d_AP','native_3d_AP']):
   vals=[100*np.mean([x[key] for x in items if x['method']==m]) for m in present];ax.bar(range(len(vals)),vals);ax.set_xticks(range(len(vals)),present,rotation=35,ha='right',fontsize=7);ax.set_ylabel(key+' (%)')
  fig.suptitle(pid+(' — seed2027 / preliminary' if len(seeds)==1 else ' — three seeds; mean'));fig.tight_layout();fig.savefig(dst/f'{pid}_performance.png',dpi=180);plt.close(fig)
  fig,ax=plt.subplots(figsize=(10,4));cells=[(n,s) for n in ['Cardiomegaly','Pleural Effusion'] for s in SOURCES]
  for j,m in enumerate(present):
   rr=[x for x in ret if x['protocol']==pid and x['method']==m and x['split']=='test' and x['disease'] in ['Cardiomegaly','Pleural Effusion']];cells=[(n,s) for n in ['Cardiomegaly','Pleural Effusion'] for s in SOURCES];vals=[100*np.mean([x['delta_AUROC'] for x in rr if (x['disease'],x['source'])==cell]) for cell in cells];ax.plot(range(4),vals,'o-',label=m)
  ax.axhline(0,color='black',linewidth=.6);ax.set_xticks(range(4),[n+'/'+s for n,s in cells],rotation=15,fontsize=8);ax.set_ylabel('Final − first AUROC (pp)');ax.legend(fontsize=7);ax.set_title(pid+(' — seed2027 / preliminary' if len(seeds)==1 else ' — three seeds; mean'));fig.tight_layout();fig.savefig(dst/f'{pid}_retention.png',dpi=180);plt.close(fig)

if __name__=='__main__':
 obj=json.loads(sys.stdin.read());figures(obj['ends'],obj['ret'],obj['seeds'],Path(sys.argv[1]))
