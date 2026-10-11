from common import *
import pandas as pd,numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from bootstrap_a import weighted
from evaluate_a import metrics
r=R/'outputs';m=pd.read_csv(r/'A_metrics.csv');stage=pd.read_csv(r/'A_stage_summary.csv');assets=read(R/'asset_catalog.json')['assets'];checks=[]
for a in assets:
 for st in a['stages']:
  for split in ['dev','test']:
   filename=(('dev_step_027170_summary.json' if split=='dev' else 'test_matched_summary.json') if a['key']=='joint' else f'{split}_{st["stage"]}_summary.json');old=read(Path(a['run_root'])/'metrics'/filename);row=stage[(stage.key==a['key'])&(stage.seed==a['seed'])&(stage.stage==st['stage'])&(stage.split==split)].iloc[0];delta=abs(float(row.mAP)-old['cumulative_mauprc']);assert delta<1e-10
   ff=old.get('average_forgetting')
   if st['stage']=='T3' and ff is not None:assert abs(row.F_AP-ff)<1e-10,(a['run_id'],row.F_AP,ff)
   checks.append({'key':a['key'],'seed':a['seed'],'stage':st['stage'],'split':split,'mAP_absolute_difference':delta,'F_AP_checked':st['stage']=='T3' and ff is not None})
pd.DataFrame(checks).to_csv(r/'A_all_summary_crosschecks.csv',index=False)
y=np.array([0,1,0,1]);z=np.array([.1,.8,.8,.9]);u={'y':y,'z':z,'patients':np.array(['a','a','b','c'])};w=np.ones((1000,3));got=weighted(u,w,np.array(['a','b','c']));expected=metrics(y,z);assert np.allclose(got[:,0],expected['AP'],atol=1e-12) and np.allclose(got[:,1],expected['AUROC'],atol=1e-12)
ops=pd.read_csv(r/'A_operating_points.csv');ops['sensitivity_change_from_first']=np.nan;ops['specificity_change_from_first']=np.nan
for _,g in ops.groupby(['key','seed','source','class_id','point']):
 if g.iloc[0].stage=='Joint':continue
 first=g[g.stage==g.iloc[0].threshold_stage]
 if len(first)!=1:continue
 for v in ['sensitivity','specificity']:ops.loc[g.index,v+'_change_from_first']=g[v]-first.iloc[0][v]
ops.to_csv(r/'A_operating_points.csv',index=False)
# Aggregate reliability panels preserve all ten prelisted configurations, no selection by outcome.
b=pd.read_csv(r/'A_ECE_bins.csv');figdir=r/'figures';figdir.mkdir(exist_ok=True);keys=list(dict.fromkeys(a['key'] for a in assets));colors=plt.cm.tab10(np.linspace(0,1,len(keys)))
for c in [1,10]:
 for source in ['native_2d','native_3d']:
  fig,axes=plt.subplots(3,4,figsize=(14,9),sharex=True,sharey=True)
  for ii,seed in enumerate([2027,2028,2029]):
   for jj,st in enumerate(['T0','T1','T2','T3']):
    ax=axes[ii,jj];ax.plot([0,1],[0,1],color='gray',linestyle='--',linewidth=.7)
    for key,color in zip(keys,colors):
     ss='Joint' if key=='joint' and st=='T3' else st
     if key=='joint' and st!='T3':continue
     q=b[(b.key==key)&(b.seed==seed)&(b.stage==ss)&(b.split=='test')&(b.source==source)&(b.class_id==c)&(b.n>0)].sort_values('bin')
     if len(q):ax.plot(q.mean_probability,q.positive_rate,marker='.',linewidth=.8,color=color,label=key)
    ax.set_title(f'seed {seed}, {st}');ax.set_xlim(0,1);ax.set_ylim(0,1)
    if jj==0:ax.set_ylabel('Observed positive fraction')
    if ii==2:ax.set_xlabel('Mean predicted probability')
  handles=[plt.Line2D([],[],color=col,label=key) for key,col in zip(keys,colors)];fig.legend(handles=handles,loc='lower center',ncol=5);fig.suptitle(f'{["Cardiomegaly","Pleural Effusion"][[1,10].index(c)]} / {source}: silver-label reliability, 10 fixed bins');fig.tight_layout(rect=[0,.07,1,.95]);fig.savefig(figdir/f'A_reliability_c{c}_{source}.png',dpi=140);plt.close(fig)
write(r/'A_status.json',{'status':'COMPLETE_STATISTICS','systems':30,'all_summary_crosschecks':len(checks),'bootstrap':read(r/'A_bootstrap_status.json'),'calibration_figures':4,'original_final_package_coverage':'WAITING_ASSET; original window owns final 69/23/6 package','power':'NOT_ESTIMATED_PENDING_SPECIFICATION','utc':utc()});print('A verified',len(checks),'summaries')
