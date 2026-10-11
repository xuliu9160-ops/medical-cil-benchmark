from analysis_core import *
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.size':9,'svg.fonttype':'none','pdf.fonttype':42})
out=R/'outputs';dest=out/'figures';dest.mkdir(exist_ok=True)
def save(fig,name):
 fig.tight_layout()
 for ext in ['pdf','svg','png']:fig.savefig(dest/f'{name}.{ext}',dpi=180,bbox_inches='tight')
 plt.close(fig)
def main():
 import completed_families
 import family_pools
 import pair_support
 for pool in [14,20]:
  f=out/f'pool{pool}_dev_points.csv'
  if not f.exists():continue
  dev=pd.read_csv(f);test=pd.read_csv(out/f'pool{pool}_test_points.csv');sel=pd.read_csv(out/f'pool{pool}_selection_results.csv');fig,axes=plt.subplots(1,3,figsize=(13,4))
  for ax,seed in zip(axes,[2027,2028,2029]):
   q=dev[dev.seed==seed];ax.scatter(q.Fws*100,q.mAP*100,s=20,c='gray',alpha=.65);ax.axvline(2,color='black',ls='--',lw=.8,label='dev epsilon = 2 pp')
   for criterion,color,marker in [('max_mAP','#c23b23','X'),('constrained','#146f91','s')]:
    w=sel[(sel.seed==seed)&(sel.criterion==criterion)&(sel.epsilon==.02)]
    if len(w) and w.iloc[0].status=='SELECTED':
     row=q[q.key==w.iloc[0].key].iloc[0];ax.scatter([row.Fws*100],[row.mAP*100],color=color,marker=marker,s=75,label=f'{criterion}: {row.key}');ax.annotate(row.key,(row.Fws*100,row.mAP*100),fontsize=8,xytext=(4,5),textcoords='offset points')
   ax.set(xlabel='dev Fws (AUROC pp loss)',ylabel='dev mAP (%)',title=f'{pool} candidates / seed {seed}');ax.legend(fontsize=7)
  save(fig,f'pool{pool}_dev_selection')
  fig,axes=plt.subplots(1,3,figsize=(13,3.8))
  for ax,seed in zip(axes,[2027,2028,2029]):
   q=sel[(sel.seed==seed)&(sel.criterion.isin(['max_mAP','constrained']))&(sel.epsilon==.02)];x=np.arange(len(q));ax.bar(x-.18,q.test_mAP*100,.36,label='test mAP (%)');ax.bar(x+.18,q.test_Fws*100,.36,label='test Fws (AUROC pp loss)');ax.axhline(5,color='gray',ls=':',lw=.8);ax.set_xticks(x,q.key,rotation=20);ax.set(title=f'seed {seed}',ylabel='Reported metric ×100');ax.legend(fontsize=7)
  save(fig,f'pool{pool}_selected_test')
  fig,ax=plt.subplots(figsize=(5.5,4));colors={2027:'#c23b23',2028:'#146f91',2029:'#568230'}
  for seed,g in test.groupby('seed'):ax.scatter(g.Fmean*100,g.Fws*100,label=f'seed {seed}',color=colors[seed],s=20)
  ax.set(xlabel='Four-cell Fmean (AUROC pp loss)',ylabel='Same four-cell Fws (AUROC pp loss)',title=f'{pool}-pool fixed test retention');ax.legend();save(fig,f'pool{pool}_Fmean_Fws')
  flip=out/f'pool{pool}_negative_flips.csv'
  if flip.exists():
   df=pd.read_csv(flip);q=df[(df.point=='sensitivity90')&(df.source=='native_2d')&(df.class_id==1)];fig,axes=plt.subplots(1,3,figsize=(13,4))
   for ax,seed in zip(axes,[2027,2028,2029]):
    g=q[q.seed==seed];x=np.arange(len(g));ax.bar(x-.18,g.lost_over_all_positive*100,.36,label='Lost / all positive');ax.bar(x+.18,g.lost_over_old_true_positive*100,.36,label='Lost / old true positive');ax.set_xticks(x,g.key,rotation=65,ha='right');ax.set(title=f'CM CXR / seed {seed}',ylabel='Positive-record rate (%)');ax.legend(fontsize=7)
   save(fig,f'pool{pool}_CM_CXR_negative_flips')
   for metric,label in [('lost_over_all_positive','Lost / all positive (%)'),('lost_over_old_true_positive','Lost / old true positive (%)'),('sensitivity_change','Sensitivity change (pp)')]:
    heat=df.copy();heat['row_label']=heat.key+' / '+heat.seed.astype(str);heat['cell_label']=heat.class_name+' / '+heat.source+' / '+heat.point;matrix=heat.pivot(index='row_label',columns='cell_label',values=metric)*100
    fig,ax=plt.subplots(figsize=(13,max(4,.32*len(matrix))));im=ax.imshow(matrix.to_numpy(),aspect='auto',cmap='RdBu_r' if metric=='sensitivity_change' else 'YlOrRd');ax.set_xticks(np.arange(len(matrix.columns)),matrix.columns,rotation=55,ha='right',fontsize=7);ax.set_yticks(np.arange(len(matrix)),matrix.index,fontsize=8);ax.set_title(f'{pool}-pool selected/fixed configs: {label}');fig.colorbar(im,ax=ax,label=label);save(fig,f'pool{pool}_four_cell_{metric}')
  c=out/f'pool{pool}_class_stage_metrics.csv'
  if c.exists():
   df=pd.read_csv(c);fig,axes=plt.subplots(4,3,figsize=(12,12))
   for row,(s,cl) in enumerate(CELLS):
    for col,seed in enumerate([2027,2028,2029]):
     ax=axes[row,col]
     for key in ['mas','mas_lambda_0p5','mas_lambda_0p25','si']:
      q=df[(df.seed==seed)&(df.key==key)&(df.split=='test')&(df.source==s)&(df.class_id==cl)].sort_values('stage');ax.plot(q.stage,q.AUROC*100,marker='o',label=key)
     ax.set(title=f'{CLASSES[cl]} / {s} / seed {seed}',ylabel='AUROC (%)',xlabel='Saved stage checkpoint');ax.legend(fontsize=6)
   save(fig,f'pool{pool}_source_retention')
 ci_file=out/('pool20_paired_CI.csv' if (out/'pool20_paired_CI.csv').exists() else 'pool14_paired_CI.csv');external=out/'B2_MAS_paired_CI.csv'
 if ci_file.exists():
  fig,axes=plt.subplots(1,2,figsize=(12,5));internal=pd.read_csv(ci_file);internal=internal[(internal.scope=='MAS_primary')&(internal.metric=='CM_CXR_delta')].rename(columns={'a':'key'})
  for ax,(name,df) in zip(axes,[('Internal fixed test',internal),('CheXpert validation',pd.read_csv(external) if external.exists() else pd.DataFrame())]):
   if len(df):
    df=df.sort_values(['key','seed']);y=np.arange(len(df));ax.errorbar(df.estimate*100,y,xerr=np.vstack([(df.estimate-df.CI95_low)*100,(df.CI95_high-df.estimate)*100]),fmt='o',capsize=3);ax.set_yticks(y,[f'{r.key} / {r.seed}' for r in df.itertuples()]);ax.axvline(0,color='gray',ls='--');ax.set(title=name,xlabel='Low − MAS1 CM CXR retention ΔAUROC (pp)')
  fig.suptitle('10,000 paired patient-cluster resamples; 95% percentile CI');save(fig,'MAS_paired_CI')
 gates=[read(out/f'gate_{fam}.json') for fam in ['ewc','si','lwf'] if (out/f'gate_{fam}.json').exists()]
 if gates:
  fig,axes=plt.subplots(len(gates),3,figsize=(12,4*len(gates)),squeeze=False)
  for row,gate in enumerate(gates):
   for ax,d in zip(axes[row],gate['seeds']):
    q=sorted(d['points'],key=lambda p:p['strength']);x=[p['strength'] for p in q];ax.plot(x,[p['Fws']*100 for p in q],'o-',label='dev Fws (AUROC pp loss)');twin=ax.twinx();twin.plot(x,[p['T3_dev_mAP']*100 for p in q],'s--',color='#b75c20',label='dev mAP (%)');ax.set(xscale='log',xlabel='Frozen strength',ylabel='dev Fws (AUROC pp loss)',title=f"{gate['family']} seed {d['seed']} / {d['status']}");twin.set_ylabel('dev mAP (%)',color='#b75c20')
  save(fig,'three_point_strength')
 stab=out/'S_selection_stability.csv'
 if stab.exists():
  df=pd.read_csv(stab);fig,axes=plt.subplots(1,3,figsize=(12,3.5))
  for ax,seed in zip(axes,[2027,2028,2029]):
   for crit,g in df[df.seed==seed].groupby('criterion'):ax.plot(g.fraction*100,g.same_as_full_frequency*100,'o-',label=crit)
   ax.set(xlabel='Available dev patients retained (%)',ylabel='Same full-dev decision (%)',title=f'seed {seed}',ylim=(0,102));ax.legend(fontsize=7)
  save(fig,'S_selection_stability')
 empirical=out/'S_test_empirical_distribution.csv'
 if empirical.exists():
  df=pd.read_csv(empirical);fig,axes=plt.subplots(1,3,figsize=(12,3.6))
  for ax,seed in zip(axes,[2027,2028,2029]):
   g=df[df.seed==seed];ax.plot(g.fraction*100,g['median']*100,'o-');ax.fill_between(g.fraction*100,g.q025*100,g.q975*100,alpha=.2);ax.axhline(0,color='gray',ls='--');ax.set(xlabel='Available test patients retained (%)',ylabel='CM CXR retention difference (pp)',title=f'MAS.25 − MAS1 / seed {seed}')
  fig.suptitle('Finite-pool subsampling 2.5–97.5% quantiles; not population CI');save(fig,'S_test_empirical_quantiles')
 write(out/'figures_completion.json',{'status':'COMPLETE_AVAILABLE_RESULTS','utc':utc(),'files':[str(p.relative_to(R)) for p in sorted(dest.iterdir())],'script_sha256':sha(__file__)})
if __name__=='__main__':main()
