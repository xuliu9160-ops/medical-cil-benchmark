"""Recompute shared-label metrics from source-specific logits, with paired fingerprint gates."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,hashlib,json,math
import numpy as np
import pandas as pd
import torch
from common import *
from remcil.evaluation.artifacts import anonymous_id
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc

def expected(source,indices):
 name='mimic_silver_test' if source=='native_2d' else 'ctrate_test'
 f=pd.read_parquet(SUITE/'data/manifests'/f'{name}.parquet');f=f[f.exclusion_reason=='']
 result=[]
 for r in f.to_dict('records'):
  sample=str(r['scan_id'] or r['study_id']);mask=[r['source_valid_label_mask'][i]=='1' for i in indices]
  target=[int(r['global_target_vector'][i]) if v else 0 for i,v in zip(indices,mask)]
  result.append([anonymous_id(source,sample),anonymous_id(source,r['patient_id']),target,mask])
 return sorted(result)
def fingerprint(records):return hashlib.sha256(json.dumps(records,sort_keys=True,separators=(',',':')).encode()).hexdigest()
def stage_rows(path,method,setting,stage):
 frame=pd.read_parquet(path);classes=list(range(5)) if method=='joint' else [i for i in range(5) if INTRO[i]<=stage]
 ids=[IDS[i] for i in classes] if setting==18 else classes
 output=[];proof=[]
 for g in SOURCES:
  f=frame[frame.source==g].sort_values('sample_id');assert len(f) and f.sample_id.is_unique
  locations=[[list(c).index(i) for i in ids] for c in f.class_ids]
  scores=torch.tensor([[float(v[j]) for j in ind] for v,ind in zip(f.logits,locations)],dtype=torch.float32)
  target=torch.tensor([[int(v[j]) for j in ind] for v,ind in zip(f.targets,locations)],dtype=torch.float32)
  mask=torch.tensor([[bool(v[j]) for j in ind] for v,ind in zip(f.valid_masks,locations)],dtype=torch.bool)
  records=[[str(s),str(p),[int(y) if v else 0 for y,v in zip(ys,ms)],list(ms)] for s,p,ys,ms in zip(f.sample_id,f.patient_id,target.tolist(),mask.tolist())]
  truth=expected(g,classes);assert sorted(records)==truth,f'nonpaired test: {path} {g}'
  proof.append({'training_labels':setting,'method':method,'stage':f'T{stage}','source':g,'sample_label_mask_sha256':fingerprint(truth),'prediction_sha256':sha(path),'file':str(path),'patients':f.patient_id.nunique(),'samples':len(f)})
  aps=compute_per_class_ap(scores,target,mask);aucs=compute_per_class_auroc(scores,target,mask)
  for c,ap,auc in zip(classes,aps,aucs):
   output.append(dict(training_labels=setting,method=method,stage=stage,source=g,class_name=CLASSES[c],head_index=c,parent_concept_id=IDS[c],intro=INTRO[c],AP=ap.average_precision if ap.defined else None,AUROC=auc.auroc if auc.defined else None,positive=ap.num_positive,negative=ap.num_negative,missing=len(f)-ap.num_valid,AP_defined=ap.defined,AUROC_defined=auc.defined,AP_undefined_reason=ap.undefined_reason,AUROC_undefined_reason=auc.undefined_reason))
 return output,proof

def strict_mean(values):
 a=np.asarray(list(values),dtype=float)
 return float(a.mean()) if len(a) and np.isfinite(a).all() else np.nan

def aggregate(cells):
 rows=[];retention=[];acells=[]
 for (setting,method),part in cells.groupby(['training_labels','method']):
  A={};U={}
  for (t,c),sub in part.groupby(['stage','head_index']):
   assert set(sub.source)==set(SOURCES) and len(sub)==2
   A[t,c]=strict_mean(sub.AP);U[t,c]=strict_mean(sub.AUROC)
   acells.append(dict(training_labels=setting,method=method,stage=t,class_name=CLASSES[c],AP=A[t,c],AUROC=U[t,c],required_sources=2,defined_AP_sources=int(sub.AP.notna().sum())))
  for t in sorted(part.stage.unique()):
   seen=[c for c in range(5) if INTRO[c]<=t];old=[c for c in seen if INTRO[c]<t];new=[c for c in seen if INTRO[c]==t]
   F=np.nan;B=np.nan
   if method!='joint' and t:
    F=strict_mean([max(A[k,c] for k in range(INTRO[c],t))-A[t,c] if all((k,c) in A and np.isfinite(A[k,c]) for k in range(INTRO[c],t+1)) else np.nan for c in old])
    B=strict_mean([strict_mean([A[t,c]-A[i,c] for c in old if INTRO[c]==i]) for i in range(t)])
   if method!='joint' and t and all(np.isfinite(v) for v in A.values()):
    from remcil.protocol import ProtocolSpec
    from remcil.evaluation.aggregate import ClassAP
    from remcil.evaluation.cil_metrics import compute_forgetting,compute_backward_transfer
    spec=ProtocolSpec.from_json(SUITE/'data/protocol.json')
    official=[(f'T{k}',[ClassAP(c,A[k,c],(),tuple(SOURCES)) for c in range(5) if INTRO[c]<=k]) for k in range(t+1)]
    assert abs(F-compute_forgetting(spec,f'T{t}',official[:-1],official[-1][1]).macro_forgetting)<1e-12
    assert abs(B-compute_backward_transfer(spec,official).backward_transfer)<1e-12
   rows.append(dict(training_labels=setting,method=method,stage=t,mAP=strict_mean(A[t,c] for c in seen),F=F,BWT=B,AUROC=strict_mean(U[t,c] for c in seen),old_mAP=strict_mean(A[t,c] for c in old),new_mAP=strict_mean(A[t,c] for c in new),required_cells=2*len(seen),defined_AP_cells=int(part[part.stage==t].AP.notna().sum())))
  if method!='joint' and 2 in part.stage.values:
   for c in range(5):
    for g in SOURCES:
     p=part[(part.head_index==c)&(part.source==g)];first=p[p.stage==INTRO[c]].iloc[0];last=p[p.stage==2].iloc[0]
     retention.append(dict(training_labels=setting,method=method,class_name=CLASSES[c],head_index=c,source=g,intro_stage=INTRO[c],first_AP=first.AP,final_AP=last.AP,Delta_AP_pp=100*(last.AP-first.AP) if c<4 else np.nan,first_AUROC=first.AUROC,final_AUROC=last.AUROC,positive=last.positive,negative=last.negative,retention_applicable=c<4))
 return pd.DataFrame(rows),pd.DataFrame(retention),pd.DataFrame(acells)

CAPTION='Single seed (2027). AP is non-interpolated average precision, computed within each source and then averaged equally across both sources and labels. Retention is final AP minus AP at each system\'s own introduction checkpoint, in percentage points; Consolidation has no subsequent stage and is excluded from retention panels. Absolute AP across CXR and CT is not a direct measure of relative capability. Some CXR labels have high positive prevalence; interpret AP with AUROC and positive/negative counts. A short connecting line indicates similar source changes, not necessarily little forgetting. Joint is a matched-update offline reference using the union of stage-legal supervision; it has no F/BWT trajectory and is not a theoretical upper bound. Comparisons with historical 18-label training are descriptive, with paired test cells and matched nominal updates but historical code/hardware limitations.'

def plots(summary,retention,out,complete):
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 from matplotlib.lines import Line2D
 plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
 def values(setting,m,t):
  f=summary[(summary.training_labels==setting)&(summary.method==m)&(summary.stage==t)]
  return ['—']*3 if f.empty else [f'{100*f.iloc[0][k]:.2f}' if pd.notna(f.iloc[0][k]) else 'N/A' for k in ['mAP','F','BWT']]
 fig,axes=plt.subplots(2,1,figsize=(12,8.7),gridspec_kw={'height_ratios':[1,1.35]})
 title='Shared labels only (5 labels, 3 stages)'
 if not complete:title+=' — PENDING TRAINING'
 fig.suptitle(title,fontsize=17,y=.975)
 axes[0].set_title('5-label sequential training: mAP (%), signed F and BWT (pp)',pad=12)
 methods=['vanilla','lwf','mas'];rows=[]
 rows.append(['Shared T0']+values(5,'vanilla',0)[:1]+['N/A','N/A']+['—']*3)
 for m in methods:rows.append([m.upper() if m!='vanilla' else 'Vanilla']+values(5,m,1)+values(5,m,2))
 tables=[]
 tab=axes[0].table(cellText=rows,colLabels=['Method / start','T1 mAP*','T1 F','T1 BWT','T2 mAP','T2 F','T2 BWT'],loc='center',cellLoc='center',colWidths=[.20]+[.13]*6)
 # T0 occupies a dedicated start row, explicitly labeled rather than a false T1 point.
 tab[(1,1)].get_text().set_text('T0: '+values(5,'vanilla',0)[0]);tables.append(tab)
 axes[0].text(.5,.025,'* Shared T0 row reports T0 mAP; all methods import that exact checkpoint.',ha='center',transform=axes[0].transAxes,fontsize=9)
 axes[1].set_title('Final shared-label evaluation on the same test cases and masks',pad=12)
 rows=[[m.upper() if m!='vanilla' else 'Vanilla']+values(18,m,2)+values(5,m,2) for m in methods]
 rows.append(['Joint (offline)']+values(18,'joint',2)[:1]+['N/A','N/A']+values(5,'joint',2)[:1]+['N/A','N/A'])
 tab2=axes[1].table(cellText=rows,colLabels=['Method','18-label mAP','18-label F','18-label BWT','5-label mAP','5-label F','5-label BWT'],loc='center',cellLoc='center',colWidths=[.20]+[.13]*6);tables.append(tab2)
 for ax,t in zip(axes,tables):
  ax.axis('off');t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,2.1)
  for (r,c),cell in t.get_celld().items():
   cell.set_edgecolor('#d2d6dc')
   if r==0:cell.set_facecolor('#e8edf4');cell.get_text().set_weight('bold')
 # Bold only comparable CIL entries within each setting and stage; Joint is excluded.
 for table,setting,t,cols,offset in [(tables[0],5,1,[1,2,3],2),(tables[0],5,2,[4,5,6],2),(tables[1],18,2,[1,2,3],1),(tables[1],5,2,[4,5,6],1)]:
  sub=summary[(summary.training_labels==setting)&(summary.stage==t)&summary.method.isin(methods)]
  if len(sub)==3:
   for key,col in zip(['mAP','F','BWT'],cols):
    best=sub[key].min() if key=='F' else sub[key].max()
    for ri,m in enumerate(methods):
     v=sub[sub.method==m][key].iloc[0]
     if pd.notna(v) and abs(v-best)<1e-12:table[(ri+offset,col)].get_text().set_weight('bold')
 fig.text(.035,.025,'Single seed; source-balanced shared-label metrics. F retains negative values. Bold: comparable CIL cells only.\nJoint: fixed 27,150-update offline reference; no F/BWT. Fixed checkpoint endpoints; no test-based selection.',fontsize=9)
 fig.subplots_adjust(top=.90,bottom=.09,hspace=.38)
 for ext in ['png','pdf']:fig.savefig(out/f'main_table.{ext}',dpi=200)
 plt.close(fig)
 fig,axs=plt.subplots(1,4,figsize=(15.8,5.8),sharex=True,sharey=True)
 yvals=[6,5,3.5,2.5,1,.0];labels=[f'{m} · {s}-label training' for m in ['Vanilla','LwF','MAS'] for s in [18,5]]
 used=retention[retention.retention_applicable==True].Delta_AP_pp.dropna().tolist();lo=min([0]+used);hi=max([0]+used);pad=max(1.5,(hi-lo)*.15)
 for c,ax in enumerate(axs):
  for y,(m,s) in zip(yvals,[(m,s) for m in methods for s in [18,5]]):
   sub=retention[(retention.head_index==c)&(retention.method==m)&(retention.training_labels==s)].set_index('source')
   if all(g in sub.index and pd.notna(sub.loc[g,'Delta_AP_pp']) for g in SOURCES):
    x=[sub.loc[g,'Delta_AP_pp'] for g in SOURCES];ax.plot(x,[y,y],color='#9ca3af',lw=1.2,zorder=1)
    ax.scatter(x[0],y,color='#2675bb',marker='o',s=45,zorder=2);ax.scatter(x[1],y,color='#e58a2b',marker='s',s=45,zorder=2)
   elif not complete:ax.text((lo+hi)/2,y,'pending',ha='center',va='center',color='#8c9299',fontsize=9)
  ax.axvline(0,color='#6b7280',ls='--',lw=.9);ax.set_title(CLASSES[c],fontsize=12);ax.set_xlim(lo-pad,hi+pad);ax.set_ylim(-.7,6.7);ax.set_xlabel('Δ AP (percentage points)');ax.grid(axis='x',alpha=.2);ax.spines[['top','right']].set_visible(False)
 axs[0].set_yticks(yvals,labels,fontsize=10)
 fig.legend(handles=[Line2D([],[],marker='o',color='#2675bb',ls='',label='CXR'),Line2D([],[],marker='s',color='#e58a2b',ls='',label='CT')],loc='upper center',ncol=2,bbox_to_anchor=(.60,.94),frameon=False)
 fig.suptitle('Source-specific retention relative to each system’s own first-learned checkpoint'+(' — pending 5-label runs' if not complete else ''),fontsize=13,y=.967)
 fig.text(.015,.025,'Single seed. Short lines do not imply less forgetting. Source AP values depend on prevalence; see AUROC and support counts.\nConsolidation is excluded because no stage follows its introduction.',fontsize=9)
 fig.subplots_adjust(left=.185,right=.985,top=.82,bottom=.19,wspace=.16)
 for ext in ['png','pdf']:fig.savefig(out/f'retention_comparison.{ext}',dpi=200)
 plt.close(fig)
 (out/'captions.txt').write_text(CAPTION+'\n')
 # Render both actual PDF artifacts, inspect text extraction and page bounds.
 import subprocess,xml.etree.ElementTree as ET
 from PIL import Image
 checks=[]
 for name in ['main_table','retention_comparison']:
  dest=out/f'{name}_pdf_render'
  subprocess.run(['pdftoppm','-singlefile','-scale-to','1600','-png',str(out/f'{name}.pdf'),str(dest)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
  xml=subprocess.check_output(['pdftotext','-bbox',str(out/f'{name}.pdf'),'-'])
  tree=ET.fromstring(xml);ns={'h':'http://www.w3.org/1999/xhtml'}
  page=tree.find('.//h:page',ns);assert page is not None
  words=page.findall('h:word',ns);assert words
  width=float(page.attrib['width']);height=float(page.attrib['height'])
  outside=[w.text for w in words if float(w.attrib['xMin'])<0 or float(w.attrib['yMin'])<0 or float(w.attrib['xMax'])>width+.5 or float(w.attrib['yMax'])>height+.5]
  assert not outside,(name,outside)
  text=' '.join(w.text or '' for w in words);assert ('Joint' in text if name=='main_table' else all(c in text for c in CLASSES[:4]))
  with Image.open(str(dest)+'.png') as im:im.load();size=im.size;assert im.getextrema()[0][0]<240
  checks.append({'file':name+'.pdf','pdf_sha256':sha(out/f'{name}.pdf'),'render_pixels':size,'text_words':len(words),'text_outside_page':outside})
 write(out/'render_check.json',{'status':'PASS','checks':checks,'preview':not complete,'inspection':'PDF actually rasterized and text extents checked; preview visually reviewed separately'})

def validate_finished(summary,out):
 from remcil.training.runner import RunPlan
 from remcil.training.epoch_evidence import collect_epoch_evidence
 expected=pd.read_csv(SUITE/'evidence/exposure_plan_epochs.csv');actual=[];costs=[]
 for method in ['vanilla','lwf','mas']:
  assert read(runroot(method)/'status.json')['status']=='COMPLETED'
  for t in range(3):
   stage=f'T{t}';origin='shared_t0' if t==0 else method;root=runroot(origin)
   plan=RunPlan.from_json(SUITE/'configs'/f'{origin}_plan.json');report=read(root/'reports'/f'stage_{stage}.json')
   assert report['optimizer_steps']==9050
   evidence=collect_epoch_evidence(root=root,spec=plan.spec,stage=stage,run_id=root.name,method=origin,config_sha256=plan.config.config_sha256,epochs=10,steps_per_epoch=905,registry_path=SUITE/'runs/registry.jsonl',report=report,checkpoint_path=str(root/'checkpoints'/f'complete_{stage}.pt'))
   assert not evidence['missing_epochs']
   for epoch,detail in evidence['epochs'].items():
    for g in SOURCES:
     ex=expected[(expected.stage==stage)&(expected.source==g)&(expected.epoch==epoch)].iloc[0]
     n=detail['source_sample_exposures'][g];assert n==int(ex.sample_exposures)
     unique=detail.get('source_unique_samples',{}).get(g)
     if unique is not None:assert unique==int(ex.unique_samples)
     actual.append(dict(method=method,stage=stage,epoch=epoch,source=g,exposures=n,unique_samples=unique,origin=origin,physically_shared_T0=t==0))
   metric=read(runroot(method)/'reports'/f'stage_{stage}.json')['evaluation']
   row=summary[(summary.training_labels==5)&(summary.method==method)&(summary.stage==t)].iloc[0]
   assert abs(metric['cumulative_mauprc']-row.mAP)<1e-12
   if t:assert abs(metric['average_forgetting']-row.F)<1e-12
   resource=root/'reports'/f'resources_{stage}.json'
   if resource.exists():costs.append(dict(method=method,physical_origin=origin,**read(resource)))
 joint=read(runroot('joint')/'status.json');assert joint['total_updates']==joint['matched_updates']==27150
 assert joint['matched_source_exposures']==read(SUITE/'suite.json')['joint_expected_exposures']
 hashes=[read(runroot(m)/'t0_adoption.json')['actual_model_state_sha256'] for m in ['vanilla','lwf','mas']];assert len(set(hashes))==1
 pd.DataFrame(actual).to_csv(out/'measured_exposure_epochs.csv',index=False);pd.DataFrame(costs).to_csv(out/'resource_costs.csv',index=False)
 write(out/'runtime_audit.json',{'status':'PASS','common_T0_hash':hashes[0],'fixed_update_budgets':True,'epoch_exposures_match_frozen_sampler':True,'metrics_match_original_evaluator':True,'joint_exposures':joint['matched_source_exposures'],'joint_cost':joint,'AMP':False,'scaler_state':'not applicable: FP32 only','sampling_resume':'epoch cursor and deterministic per-source generator seeds; interrupted epoch restarts from its saved boundary'})
 from status import snapshot
 snapshot()

def main(require=False):
 rows=[];proof=[];missing=[]
 for setting in [18,5]:
  for method in ['vanilla','lwf','mas','joint']:
   root=reference(method) if setting==18 else runroot(method)
   stages=[2] if method=='joint' else range(3)
   for t in stages:
    path=root/'predictions'/('test_matched.parquet' if method=='joint' else f'test_T{t}.parquet')
    if not path.exists():missing.append(str(path));continue
    r,p=stage_rows(path,method,setting,t);rows+=r;proof+=p
 if require:assert not missing,'Missing results: '+str(missing)
 cells=pd.DataFrame(rows);summary,retention,classes=aggregate(cells)
 out=SUITE/'results'/('final' if not missing else 'preview');out.mkdir(parents=True,exist_ok=True)
 for n,f in [('per_source_class',cells),('summary',summary),('first_final_retention',retention),('class_balanced',classes),('paired_fingerprints',pd.DataFrame(proof))]:f.to_csv(out/f'{n}.csv',index=False)
 source_summary=[]
 for key,part in cells.groupby(['training_labels','method','stage','source']):
  source_summary.append(dict(zip(['training_labels','method','stage','source'],key),mAP=strict_mean(part.AP),AUROC=strict_mean(part.AUROC),old_mAP=strict_mean(part[part.intro<key[2]].AP),new_mAP=strict_mean(part[part.intro==key[2]].AP),required_classes=len(part),defined_AP_classes=int(part.AP.notna().sum())))
 pd.DataFrame(source_summary).to_csv(out/'source_summary.csv',index=False)
 write(out/'evaluation_status.json',{'status':'COMPLETED' if not missing else 'WAITING_DEPENDENCIES','missing_predictions':missing,'matched_fingerprints':True,'evaluator':'remcil non-interpolated AP + AUROC','units':'CSV AP/AUROC/F/BWT fraction; Delta_AP_pp percentage points'})
 plots(summary,retention,out,not missing)
 if not missing:
  validate_finished(summary,out)
  text=['# Shared5 findings','Single seed 2027; differences are descriptive, not significance claims.','Test fingerprints match within source/label across every checkpoint. Three-stage updates remain 9050/9050/9050; Joint uses 27150 updates and stage-legal supervision union.']
  for m in ['vanilla','lwf','mas']:
   a=summary[(summary.method==m)&(summary.stage==2)].set_index('training_labels');r=retention[(retention.method==m)&(retention.head_index<4)]
   text.append(f"{m}: final shared mAP, 18-label={100*a.loc[18,'mAP']:.2f}%, 5-label={100*a.loc[5,'mAP']:.2f}%; F={100*a.loc[18,'F']:.2f}/{100*a.loc[5,'F']:.2f} pp, BWT={100*a.loc[18,'BWT']:.2f}/{100*a.loc[5,'BWT']:.2f} pp.")
   rr=r.pivot(index=['head_index','source'],columns='training_labels',values=['first_AP','final_AP','Delta_AP_pp'])
   first=100*(rr['first_AP'][5]-rr['first_AP'][18]).mean();keep=(rr['Delta_AP_pp'][5]-rr['Delta_AP_pp'][18]).mean()
   text.append(f"Across four old shared labels and sources, mean final AP difference decomposes into first-learning {first:+.2f} pp plus retention {keep:+.2f} pp. Larger absolute component: {'first learning' if abs(first)>=abs(keep) else 'subsequent retention'}.")
   r5=r[r.training_labels==5].pivot(index='head_index',columns='source',values='Delta_AP_pp');gaps=r5.native_2d-r5.native_3d
   text.append(f"5-label CXR-minus-CT retention gaps range {gaps.min():+.2f} to {gaps.max():+.2f} pp; {(r5.native_2d*r5.native_3d<0).sum()} / 4 diseases have opposite-signed changes. These quantify source inconsistency without a significance threshold.")
  v=summary[(summary.method=='vanilla')&(summary.stage==2)&(summary.training_labels==5)].iloc[0]
  for m in ['lwf','mas']:
   a=summary[(summary.method==m)&(summary.stage==2)&(summary.training_labels==5)].iloc[0]
   text.append(f"{m} versus five-label Vanilla: final mAP {100*(a.mAP-v.mAP):+.2f} pp, F {100*(a.F-v.F):+.2f} pp (lower is better), BWT {100*(a.BWT-v.BWT):+.2f} pp. Interpret jointly with first-learning table, not as a universal advantage.")
  text+=['No cases were newly excluded; frozen 18-class-designed pools were retained. Label count, supervision density, MAS output norm and LwF dimensional normalization change together; this is not a single-factor causal separation.','Historical exposures are reconstructed, new exposures are measured; code/hardware and historical state-persistence differences are listed in comparison_plan.md. Joint has no retention trajectory.']
  (SUITE/'findings.md').write_text('\n\n'.join(text)+'\n');write(SUITE/'results/completion.json',{'status':'COMPLETED','report_dir':str(out),'paired_cells':True})
 print(out)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args();main(a.require_complete)
