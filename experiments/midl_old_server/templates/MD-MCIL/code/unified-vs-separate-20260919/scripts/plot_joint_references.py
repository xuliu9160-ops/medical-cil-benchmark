#!/usr/bin/env python3
"""Final-only comparison to independently trained Joint; no fabricated F/BWT."""
import argparse, hashlib, json, statistics, sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from remcil.protocol import ProtocolSpec
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc
METHODS=['vanilla','er','lwf','ewc','mas','derpp']
LABELS={'vanilla':'Fine-tuning (Vanilla)','er':'ER','lwf':'LwF','ewc':'EWC','mas':'MAS','derpp':'DER++','joint':'Joint (matched)','joint_extra':'Joint (extra budget)'}


def read(p):return json.loads(Path(p).read_text())
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(fig,out,name):
    for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=320,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def verify_predictions(path,details,reference,spec):
    frame=pd.read_parquet(path).sort_values(['source','sample_id']).reset_index(drop=True)
    keys=['source','sample_id','patient_id']
    if frame.duplicated(['source','sample_id']).any():raise ValueError('duplicate test sample')
    for k in ['class_ids','targets','valid_masks']:
        if reference is not None and not np.array_equal(np.stack(frame[k]),np.stack(reference[k])):raise ValueError(f'test {k} differs')
    if reference is not None and not frame[keys].equals(reference[keys]):raise ValueError('test cohort differs')
    if not np.array_equal(np.stack(frame.class_ids),np.tile(np.arange(spec.num_classes),(len(frame),1))):raise ValueError('wrong full head mapping')
    records={(r['source'],r['class_id']):r for r in details}
    for source,part in frame.groupby('source'):
        logits=torch.tensor(np.stack(part.logits),dtype=torch.float32)
        targets=torch.tensor(np.stack(part.targets),dtype=torch.float32)
        masks=torch.tensor(np.stack(part.valid_masks),dtype=torch.bool)
        ap=compute_per_class_ap(logits,targets,masks);auc=compute_per_class_auroc(logits,targets,masks)
        for a,u in zip(ap,auc):
            r=records[source,a.class_index]
            for actual,saved in [(a.average_precision if a.defined else None,r['AP']),(u.auroc if u.defined else None,r['AUROC'])]:
                if (actual is None)!=(saved is None) or actual is not None and abs(actual-saved)>1e-12:raise ValueError('per-sample metric recomputation failed')
            if (a.num_positive,a.num_negative)!=(r['positive'],r['negative']):raise ValueError('support mismatch')
    return frame


def aggregate(spec,details):
    records={(r['source'],r['class_id']):r for r in details};aps=[];aucs=[]
    for c,name in enumerate(spec.global_classes):
        sources=spec.sources_supervising(name)
        aps.append(statistics.mean(records[s,c]['AP'] for s in sources))
        aucs.append(statistics.mean(records[s,c]['AUROC'] for s in sources))
    new=list(spec.introduced_class_indices(spec.stage_names[-1]));old=[c for c in range(spec.num_classes) if c not in new]
    return {'mAP':statistics.mean(aps),'AUROC':statistics.mean(aucs),
        'old_mAP':statistics.mean(aps[c] for c in old),'new_mAP':statistics.mean(aps[c] for c in new),
        'old_AUROC':statistics.mean(aucs[c] for c in old),'new_AUROC':statistics.mean(aucs[c] for c in new)}


def plot_table(table,out,protocol,steps):
    columns=['mAP','AUROC','old_mAP','new_mAP','old_AUROC','new_AUROC','F','BWT']
    headings=['mAP ↑','AUROC ↑','Old AP ↑','New AP ↑','Old AUC ↑','New AUC ↑','Signed F ↓','BWT ↑']
    vals=[['N/A' if pd.isna(row[c]) else f'{row[c]*100:.2f}' for c in columns] for _,row in table.iterrows()]
    fig,ax=plt.subplots(figsize=(15.5,4.4+.3*(len(table)-7)));ax.axis('off')
    t=ax.table(cellText=vals,rowLabels=table.label.tolist(),colLabels=headings,loc='center',cellLoc='center',colWidths=[.115]*8)
    t.auto_set_font_size(False);t.set_fontsize(11);t.scale(1,1.7)
    for (r,c),cell in t.get_celld().items():
        cell.set_edgecolor('#d1d5db')
        if r==0:cell.set_facecolor('#e6eef8');cell.get_text().set_weight('bold')
        elif r%2:cell.set_facecolor('#f6f8fb')
    for j,c in enumerate(columns):
        valid=table[c].dropna()
        if len(valid):
            best=valid.min() if c=='F' else valid.max()
            for i,v in enumerate(table[c]):
                if pd.notna(v) and abs(v-best)<1e-12:t[i+1,j].get_text().set_weight('bold')
    ax.set_title(f'{protocol.replace("_"," ").title()} | Final 18-class comparison | seed 2027',fontsize=16,pad=20)
    fig.text(.5,.035,f'AP/AUROC: %. F/BWT: percentage points. Joint matched budget: {steps:,} updates. Fixed silver test.\n'
        'Joint preserves original exposed labels; static reference: F/BWT N/A. Old/new groups follow the original final stage.\n'
        'Single seed; device differences and any extra-budget checkpoint are disclosed in README.',ha='center',fontsize=9)
    save(fig,out,'final_comparison')


def plot_gaps(frame,out,label):
    pairs=frame[['class_name','source']].drop_duplicates().values.tolist()
    fig,axs=plt.subplots(1,2,figsize=(15,8.5),sharey=True)
    for ax,col,title in zip(axs,['gap_AP_pp','gap_AUROC_pp'],['Joint − method: AP (pp)','Joint − method: AUROC (pp)']):
        values=np.array([[frame[(frame.class_name==c)&(frame.source==s)&(frame.method==m)].iloc[0][col] for m in METHODS] for c,s in pairs])
        bound=max(1,float(np.abs(values).max()));im=ax.imshow(values,cmap='RdBu',vmin=-bound,vmax=bound,aspect='auto')
        ax.set_xticks(range(6),['Vanilla','ER','LwF','EWC','MAS','DER++']);ax.set_title(title)
        ax.set_yticks(range(len(pairs)),[c+' · '+('CXR' if s=='native_2d' else 'CT') for c,s in pairs])
        for i in range(values.shape[0]):
            for j in range(6):ax.text(j,i,f'{values[i,j]:+.2f}',ha='center',va='center',color='white' if abs(values[i,j])>.55*bound else '#111827',fontsize=10)
        fig.colorbar(im,ax=ax,fraction=.04,pad=.03)
    fig.suptitle(f'{label}: absolute final performance gap to matched-budget Joint',fontsize=15)
    fig.text(.5,.025,'Positive: Joint is higher. Negative gaps are retained. Single seed; CXR AP can be dominated by high positive prevalence.\nAll five shared diseases are included here; this is an absolute final-performance comparison, not a forgetting plot.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.07,1,.95]);save(fig,out,'shared_disease_final_gaps')


def run(suite_path):
    suite=read(suite_path);suite_dir=Path(suite_path).parent
    for job in suite['jobs']:
        cfg=read(job['config']);root=Path(job['run_root']);status=read(root/'status.json')
        if status['status']!='COMPLETED':raise ValueError(f'{job["protocol"]} Joint incomplete')
        plan=read(cfg['original_plan']);spec=ProtocolSpec.from_json(plan['protocol']);final=spec.stage_names[-1]
        old=read(cfg['original_suite']);oldjobs={j['method']:j for j in old['jobs']}
        out=suite_dir/job['protocol']/'figures'
        if out.exists():raise ValueError('refuse to overwrite result figures')
        out.mkdir(parents=True)
        rows=[];all_details=[];metrics={};ref=None;inputs={};gaps=[]
        for method in METHODS+['joint']+(['joint_extra'] if (root/'checkpoints/extra_best.pt').exists() else []):
            is_joint=method.startswith('joint');runroot=root if is_joint else Path(oldjobs[method]['run_root'])
            tag=('extra_best' if method=='joint_extra' else 'matched') if is_joint else final
            detailpath=runroot/'metrics'/f'test_{tag}_per_class.json';summarypath=runroot/'metrics'/f'test_{tag}_summary.json'
            details=read(detailpath);summary=read(summarypath);predpath=runroot/'predictions'/f'test_{tag}.parquet'
            pred=verify_predictions(predpath,details,ref,spec);ref=pred if ref is None else ref
            inputs[str(predpath)]=sha(predpath);inputs[str(detailpath)]=sha(detailpath);inputs[str(summarypath)]=sha(summarypath)
            combined=aggregate(spec,details)
            for key,original in [('mAP','cumulative_mauprc'),('old_mAP','old_mauprc'),('new_mAP','new_mauprc')]:
                if abs(combined[key]-summary[original])>1e-12:raise ValueError('macro/group recomputation mismatch')
            bwt=None
            if not is_joint:
                perclass={r['class_index']:r['average_precision'] for r in summary['per_class']}
                bwt=statistics.mean(statistics.mean(perclass[c]-read(runroot/'metrics'/f'test_{s}_summary.json')['per_class'][c]['average_precision'] for c in spec.introduced_class_indices(s)) for s in spec.stage_names[:-1])
            row={'method':method,'label':LABELS[method],'protocol':job['protocol'],'run_id':runroot.name,**combined,
                'F':None if is_joint else summary['average_forgetting'],'BWT':bwt,
                'checkpoint_updates':summary['checkpoint_updates'] if is_joint else sum(read(runroot/'reports'/f'stage_{s}.json')['optimizer_steps'] for s in spec.stage_names)}
            rows.append(row);metrics[method]={(r['source'],r['class_id']):r for r in details}
            all_details.extend([{'method':method,'protocol':job['protocol'],**r,'positive_rate':r['positive']/(r['positive']+r['negative']) if r['positive']+r['negative'] else None} for r in details])
        for reference_method in ['joint']+(['joint_extra'] if 'joint_extra' in metrics else []):
            for cid in spec.shared_class_indices:
                for source in spec.sources_supervising(spec.global_classes[cid]):
                    joint=metrics[reference_method][source,cid]
                    for method in METHODS:
                        r=metrics[method][source,cid]
                        gaps.append({'reference':reference_method,'method':method,'class_id':cid,'class_name':spec.global_classes[cid],'source':source,
                            'joint_AP':joint['AP'],'method_AP':r['AP'],'gap_AP_pp':100*(joint['AP']-r['AP']),
                            'joint_AUROC':joint['AUROC'],'method_AUROC':r['AUROC'],'gap_AUROC_pp':100*(joint['AUROC']-r['AUROC']),
                            'positive':r['positive'],'negative':r['negative'],'positive_rate':r['positive']/(r['positive']+r['negative'])})
        table=pd.DataFrame(rows);gap=pd.DataFrame(gaps);detail=pd.DataFrame(all_details)
        table.to_csv(out/'final_comparison.csv',index=False);detail.to_csv(out/'final_per_class.csv',index=False);gap.to_csv(out/'shared_disease_final_gaps.csv',index=False)
        table.to_latex(out/'final_comparison.tex',index=False,float_format='%.5f',na_rep='N/A')
        try:
            with pd.ExcelWriter(out/'reference_results.xlsx') as w:
                table.to_excel(w,sheet_name='final',index=False);detail.to_excel(w,sheet_name='per_class',index=False);gap.to_excel(w,sheet_name='shared_gaps',index=False)
        except ImportError:pass
        plot_table(table,out,job['protocol'],cfg['matched_steps']);plot_gaps(gap[gap.reference=='joint'],out,job['protocol'].replace('_',' '))
        curves=pd.DataFrame(read(root/'reports/curves.json'));curves.to_csv(out/'training_validation_curves.csv',index=False)
        fig,axs=plt.subplots(1,3,figsize=(13,3.5))
        for ax,col in zip(axs,['train_loss','dev_mAP','dev_AUROC']):
            ax.plot(curves.step,curves[col],marker='o');ax.axvline(cfg['matched_steps'],ls='--',c='grey');ax.set(xlabel='Optimizer updates',ylabel=col);ax.grid(alpha=.2)
        fig.tight_layout();save(fig,out,'training_validation_curves')
        (out/'plot_joint_references.py').write_text(Path(__file__).read_text())
        notes=f'# {job["protocol"]} final references\n\nAll prediction cohorts, target/mask arrays, class IDs and per-sample AP/AUROC were cross-checked.\nJoint uses only the original exposed supervision, scratch initialization and {cfg["matched_steps"]:,} matched updates.\nJoint GPU: {cfg["gpu"]}. Existing four-stage methods use two hardware groups; the original three-stage methods all used Blackwell.\nJoint is an empirical offline reference, not a mathematical upper bound. F/BWT are N/A; no earlier-stage Joint results are fabricated.\nOld/new groups are taken from the original final-stage definition. Any extra-budget row uses dev selection only.\nAll AP/AUROC CSV values are fractions; gaps and figure F/BWT are percentage points.\n'
        discord=gap[(gap.gap_AP_pp*gap.gap_AUROC_pp)<0]
        notes+=f'\nAP/AUROC gap signs disagree in {len(discord)}/{len(gap)} shared cells (including tiny differences); all retained.\n\n'+discord[['method','class_name','source','gap_AP_pp','gap_AUROC_pp']].to_csv(index=False)
        (out/'README.md').write_text(notes)
        (out/'verification.json').write_text(json.dumps({'status':'PASS','inputs':inputs,'joint_run':str(root),'methods':table.method.tolist(),'all_fixed_test_cohorts_equal':True,'all_predictions_recomputed':True},indent=2)+'\n')
        print(table[['label','mAP','AUROC','old_mAP','new_mAP']].to_string(index=False))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);a=p.parse_args();run(a.suite)
