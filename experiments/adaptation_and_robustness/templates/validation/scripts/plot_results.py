import os,sys,json,pathlib
import numpy as np
N=pathlib.Path(__file__).resolve().parents[1]
ORDERS=['O_PE_EARLY','O_RANDOM1','O_RANDOM2','D']
STAGES=['T0','T1','T2','T3']
SOURCES=['native_2d','native_3d']
NAMES={1:'Cardiomegaly',10:'Pleural Effusion'}
def figures(allr,ret,out):
 import matplotlib;matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 for split in ['dev','test']:
  fig,axes=plt.subplots(1,4,figsize=(16,4))
  for ax,order in zip(axes,ORDERS):
   for seed,marker in zip([2027,2028,2029],['o','s','^']):
    xs=[x for x in allr if x['order']==order and x['seed']==seed and x['split']==split and x['lambda_mas'] is not None]
    for x in xs:
     if x['Fws'] is not None and x['mAP'] is not None:ax.scatter(x['Fws']*100,x['mAP']*100,marker=marker);ax.annotate(f'{seed}/{x["lambda_mas"]}',(x['Fws']*100,x['mAP']*100),fontsize=6)
   ax.set(title=order,xlabel='Fws (pp, signed)',ylabel='mAP (%)');ax.grid(alpha=.2)
  fig.tight_layout();fig.savefig(out/f'{split}_mAP_Fws.png',dpi=160);plt.close(fig)
  fig,axes=plt.subplots(2,2,figsize=(12,8))
  for ax,(name,source) in zip(axes.flat,[(NAMES[c],s) for c in [1,10] for s in SOURCES]):
   rs=[x for x in ret if x['disease']==name and x['source']==source and x['split']==split and x['delta_AUROC'] is not None]
   ax.bar(range(len(rs)),[x['delta_AUROC']*100 for x in rs]);ax.set_xticks(range(len(rs)),[x['run_id'] for x in rs],rotation=90,fontsize=5);ax.set(title=f'{name}/{source}',ylabel='tau to T3 AUROC delta (pp)');ax.axhline(0,color='k',lw=.5)
  fig.tight_layout();fig.savefig(out/f'{split}_CM_PE_retention.png',dpi=160);plt.close(fig)
  fig,axes=plt.subplots(1,2,figsize=(11,4))
  for order in ORDERS:
   for lam in ([1.,.25] if order=='D' else [1.,.5,.25]):
    xs=[x for x in allr if x['order']==order and x['lambda_mas']==lam and x['split']==split]
    if len(xs)!=3 or any(x['Fws'] is None or x['mAP'] is None for x in xs):continue
    xx=np.array([x['Fws']*100 for x in xs]);yy=np.array([x['mAP']*100 for x in xs]);axes[0].errorbar(xx.mean(),yy.mean(),xerr=xx.std(ddof=1),yerr=yy.std(ddof=1),fmt='o',label=f'{order}/{lam}')
  axes[0].set(xlabel='Fws mean ± sample SD (pp)',ylabel='mAP mean ± sample SD (%)');axes[0].legend(fontsize=5)
  for lam in [1.,.25]:
   xs=[x for x in allr if x['order']=='D' and x['lambda_mas']==lam and x['split']==split]
   if len(xs)==3:
    vals=np.array([[x['stages'][s]['mAP']*100 for s in STAGES] for x in xs]);axes[1].errorbar(STAGES,vals.mean(0),yerr=vals.std(0,ddof=1),marker='o',label=f'DINO lambda={lam}')
  axes[1].set(ylabel='mAP (%)',title='DINO: recorded stage endpoints only');axes[1].legend(fontsize=7)
  fig.tight_layout();fig.savefig(out/f'{split}_three_seed_DINO.png',dpi=160);plt.close(fig)

if __name__=='__main__':
 data=json.load(sys.stdin);out=pathlib.Path(sys.argv[1]);assert str(out.resolve()).startswith(str(N.resolve())+'/')
 figures(data['allr'],data['ret'],out)
 import matplotlib
 (out/'plot_environment.json').write_text(json.dumps({'python':sys.executable,'python_version':sys.version,'matplotlib':matplotlib.__version__,'numpy':np.__version__,'separate_readonly_environment':True,'training_environment_modified':False}))
