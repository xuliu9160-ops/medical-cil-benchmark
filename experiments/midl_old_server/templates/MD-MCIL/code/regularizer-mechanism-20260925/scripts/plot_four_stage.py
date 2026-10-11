#!/usr/bin/env python3
"""Reproducible four-stage result figures from verified saved predictions/metrics.

Dumbbell layout adapted from the approved five-method paper figure (2026-09-10).
No training or inference occurs here; numerical values are never hand-entered.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, statistics, sys
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/mdmcil_fourstage_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
import torch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
from remcil.protocol import ProtocolSpec
from remcil.evaluation.average_precision import PerClassAP
from remcil.evaluation.cil_metrics import compute_backward_transfer, compute_forgetting
METHODS=['vanilla','er','lwf','ewc','mas','derpp']
DISPLAY={'vanilla':'Vanilla','er':'ER','lwf':'LwF','ewc':'EWC','mas':'MAS','derpp':'DER++'}
SOURCES=['native_2d','native_3d']
COLORS={'native_2d':'#0072B2','native_3d':'#D55E00'}
MARKERS={'native_2d':'o','native_3d':'s'}
CHECKS=[]


def check(name, ok, **details):
    CHECKS.append({'check':name,'status':'PASS' if ok else 'FAIL',**details})
    if not ok:raise AssertionError(name+': '+str(details))


def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_figure(fig,out,stem):
    fig.canvas.draw();renderer=fig.canvas.get_renderer();bounds=fig.bbox
    outside=[]
    for t in fig.findobj(matplotlib.text.Text):
        if not t.get_visible() or not t.get_text():continue
        b=t.get_window_extent(renderer)
        if b.x0<bounds.x0-1 or b.y0<bounds.y0-1 or b.x1>bounds.x1+1 or b.y1>bounds.y1+1:outside.append(t.get_text())
    check(stem+': text inside canvas',not outside,outside=outside)
    for fmt in ['png','pdf','svg']:fig.savefig(out/(stem+'.'+fmt),dpi=360,facecolor='white')
    plt.close(fig)


def formatted(v,signed=False):
    if v is None or pd.isna(v):return 'N/A'
    return (f'{100*v:+.2f}' if signed else f'{100*v:.2f}').replace('-', '−')


def retention_figure(out, deltas, disease_order):
    values = np.array([r['delta_ap_pp'] for r in deltas])
    lo, hi = min(0., float(values.min())), max(0., float(values.max()))
    padding = max(2.5, (hi-lo)*.15)
    limits = [math.floor((lo-padding)/2)*2., math.ceil((hi+padding)/2)*2.]
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.0), dpi=130, sharex=True)
    fig.subplots_adjust(left=.09, right=.965, top=.79, bottom=.18, hspace=.52, wspace=.29)
    fig.suptitle("Retention of shared diseases across imaging sources", x=.035, y=.968, ha="left", fontsize=19, weight="bold", color="#19232D")
    fig.text(.035, .916, "Formal benchmark v0.2.0  |  Fixed silver test  |  Seed 2027  |  10 epochs per stage", fontsize=10.5, color="#485360")
    handles = [Line2D([0], [0], marker=MARKERS[s], color="none", markerfacecolor=COLORS[s], markeredgecolor=COLORS[s], markersize=7, label=label) for s, label in zip(SOURCES, ["CXR · native 2D", "CT · native 3D"])]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.51, .894), ncol=2, frameon=False, fontsize=11, columnspacing=2.6, handletextpad=.3)
    labels_by_axes = []
    for panel_index, (ax, disease) in enumerate(zip(axes.flat, disease_order)):
        rows = [r for r in deltas if r['class_name'] == disease]
        intro = rows[0]['introduction_stage']
        ax.set_title(f"{chr(65+panel_index)}  {disease}  |  {intro} → T3", loc="left", fontsize=12, weight="bold", pad=16)
        ax.set_xlim(limits); ax.set_ylim(len(METHODS)-.4, -.65)
        ax.set_yticks(range(len(METHODS)), [DISPLAY[m] for m in METHODS], fontsize=11)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.tick_params(axis="x", labelsize=10, length=3.5, color="#8B929A", labelbottom=True)
        ax.set_xticks(np.arange(math.ceil(limits[0]/5)*5, math.floor(limits[1]/5)*5+1, 5))
        ax.spines[['top','right','left']].set_visible(False)
        ax.spines['bottom'].set_color('#8B929A'); ax.spines['bottom'].set_linewidth(.65)
        ax.axvline(0, color="#404750", lw=1, ls=(0, (4, 3)), zorder=0)
        for y in range(len(METHODS)):
            ax.axhline(y, color="#EEF0F2", lw=.65, zorder=0)
        texts = []
        for y, method in enumerate(METHODS):
            pair = {r['source']: r for r in rows if r['method']==method}
            cx, ct = [pair[s]['delta_ap_pp'] for s in SOURCES]
            yy = {"native_2d": y-.085, "native_3d": y+.085}
            ax.plot([cx,ct], [yy[s] for s in SOURCES], color="#A3A7AC", lw=1.05, zorder=1)
            for s, other in [(SOURCES[0],ct),(SOURCES[1],cx)]:
                x = pair[s]['delta_ap_pp']; left = (x < other) or (x==other and s==SOURCES[0])
                ax.scatter([x], [yy[s]], marker=MARKERS[s], s=47, c=COLORS[s], edgecolors="white", linewidths=.55, zorder=3)
                text = ax.annotate(f"{x:+.1f}".replace("-", "−"), xy=(x,yy[s]), xytext=(-7 if left else 7, 0), textcoords="offset points", ha="right" if left else "left", va="center", fontsize=10.6, color=COLORS[s], bbox=dict(facecolor="white", edgecolor="none", pad=.15), annotation_clip=False, zorder=4)
                texts.append(text)
        labels_by_axes.append((ax,texts))
    fig.text(.53, .097, "ΔAP from introduction to T3 (percentage points)", ha="center", fontsize=12)
    fig.text(.53, .058, "Negative = decline     ·     Zero = retained     ·     Positive = improvement", ha="center", fontsize=10.5, color="#485360")
    fig.text(.035, .023, 'Diseases experience different numbers of later stages. Single seed; some CXR AP values reflect highly positive-enriched valid labels.', fontsize=8.5, color='#485360')
    fig.canvas.draw(); renderer=fig.canvas.get_renderer()
    for i,(ax,texts) in enumerate(labels_by_axes):
        boxes=[t.get_window_extent(renderer) for t in texts]
        check(f"retention panel {i}: numeric labels do not overlap", all(not a.overlaps(b) for j,a in enumerate(boxes) for b in boxes[j+1:]))
        check(f"retention panel {i}: numeric labels inside axes", all(ax.bbox.x0<=b.x0 and b.x1<=ax.bbox.x1 and ax.bbox.y0<=b.y0 and b.y1<=ax.bbox.y1 for b in boxes))
    save_figure(fig, out, "shared_disease_retention")
    return limits


def table_figure(out, rows, shared_t0):
    lookup={(r['method'],r['stage']):r for r in rows}
    fig=plt.figure(figsize=(14.6,7.1),dpi=130,facecolor='white');ax=fig.add_axes([0,0,1,1]);ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
    dark,muted='#19232D','#485360'
    ax.text(.04,.95,'Class-incremental learning across four stages',fontsize=20,weight='bold',va='top',color=dark)
    ax.text(.04,.893,'Formal benchmark v0.2.0  |  Fixed silver test  |  Seed 2027  |  10 CT-anchor epochs per stage',fontsize=11,color=muted)
    ax.hlines(.855,.04,.96,color=dark,lw=1.2)
    if shared_t0:
        ax.text(.05,.816,'T0  ·  6 cumulative classes  ·  all methods verified identical',fontsize=12,weight='bold',va='center')
        ax.text(.95,.816,'mAP  '+formatted(lookup['vanilla','T0']['mAP'])+'%     F / BWT  N/A',fontsize=12,ha='right',va='center')
    else:
        ax.text(.05,.829,'T0  ·  6 classes  ·  F / BWT: N/A  ·  Actual mAP (%) for each independent run',fontsize=11,weight='bold')
        ax.text(.05,.790,'     '.join(DISPLAY[m]+': '+formatted(lookup[m,'T0']['mAP']) for m in METHODS),fontsize=11)
    ax.hlines(.759,.04,.96,color=dark,lw=.7)
    centers=np.linspace(.23,.925,9)
    ax.text(.06,.677,'Method',fontsize=12,weight='bold')
    for j,stage in enumerate(['T1','T2','T3']):
        xs=centers[3*j:3*j+3]
        ax.text(xs[1],.718,f'{stage}  ·  {[10,14,18][j]} cumulative classes',ha='center',fontsize=12,weight='bold')
        ax.hlines(.695,xs[0]-.037,xs[-1]+.037,color='#8E959D',lw=.5)
        for x,label in zip(xs,['mAP (%) ↑','F (pp) ↓','BWT (pp) ↑']):ax.text(x,.661,label,ha='center',fontsize=10.5)
    ax.hlines(.635,.04,.96,color=dark,lw=.7)
    best={}
    for stage in ['T1','T2','T3']:
        for key in ['mAP','F','BWT']:
            values={m:round(lookup[m,stage][key]*100,2) for m in METHODS};opt=(min if key=='F' else max)(values.values())
            best[stage,key]=[m for m,v in values.items() if v==opt]
    for y,m in zip(np.linspace(.586,.323,6),METHODS):
        ax.text(.06,y,DISPLAY[m],fontsize=13,va='center')
        for j,stage in enumerate(['T1','T2','T3']):
            for k,key in enumerate(['mAP','F','BWT']):
                ax.text(centers[j*3+k],y,formatted(lookup[m,stage][key],key=='BWT'),ha='center',va='center',fontsize=12,weight='bold' if m in best[stage,key] else 'normal')
    ax.hlines(.279,.04,.96,color=dark,lw=1.2)
    notes=[
        'Bold: best within each stage/metric, including ties at two decimals. mAP is non-interpolated average precision, macro-averaged over diseases.',
        'Shared diseases: equal mean of source-specific CXR and CT AP, then disease macro-average. Checkpoints: fixed last epoch; single seed.',
        'Signed F: mean over old classes of previous-best AP minus current AP; current stage excluded from the maximum. Negative values are retained.',
        'BWT: mean within each earlier introduction stage, then equal mean over those stages. Class-weighted BWT is supplied separately.',
        'Budget: 9,050 / 6,040 / 6,040 / 6,040 updates at T0–T3. CT anchors epochs; CXR exposure differs by stage. F need not equal −BWT.',
    ]
    for y,note in zip([.237,.204,.171,.138,.105],notes):ax.text(.04,y,note,fontsize=9,color=muted,va='top')
    save_figure(fig,out,'four_stage_main_table')
    return best


def main(suite_path,out):
    suite=json.loads(suite_path.read_text());protocol=json.loads((Path(suite['release'])/'protocol.json').read_text());spec=ProtocolSpec.from_dict(protocol)
    assert list(spec.stage_names)==['T0','T1','T2','T3']
    out.mkdir(parents=True,exist_ok=True)
    inputs={};rows=[];per_class=[];cohort_refs={};label_refs={};initial_states=[]
    def read(path):
        inputs[str(path)]=sha(path);return json.loads(path.read_text())
    freeze=read(Path(suite['freeze']));counts={s:spec.cumulative_head_size(s) for s in spec.stage_names}
    jobs={j['method']:j for j in suite['jobs']};apmaps={};pcmaps={};t0fingerprints=[]
    for method in METHODS:
        job=jobs[method];root=Path(job['run_root'])
        completed=read(suite_path.parent/(method+'_closeout.json'));check(method+': verified closeout',completed['status']=='PASS')
        statecheck=read(suite_path.parent/(method+'_complete_state_check.json'));check(method+': complete method state',statecheck['status']=='PASS')
        status=read(root/'status.json');manifest=read(root/'run_manifest.json');identity=read(root/'provenance.json')
        check(method+': completed formal frozen code',status['status']=='COMPLETED' and identity['git']['commit']==freeze['git_commit'] and identity['protocol_sha256']==spec.protocol_sha256)
        initial_states.append(statecheck['stages'][0]['model_state_sha256']);history=[];amap={}
        for si,stage in enumerate(spec.stage_names):
            summary=read(root/'metrics'/f'test_{stage}_summary.json');details=read(root/'metrics'/f'test_{stage}_per_class.json')
            detail={(r['source'],r['class_id']):r for r in details};pcmaps[method,stage]=detail
            aps=[];aucs=[]
            for c in range(counts[stage]):
                sources=[s for s in SOURCES if any(spec.global_classes[c] in t['supervised_classes_by_source'][s] for t in protocol['stages'])]
                ap=statistics.mean(detail[s,c]['AP'] for s in sources);auc=statistics.mean(detail[s,c]['AUROC'] for s in sources)
                check(f'{method}/{stage}/{c}: class AP source aggregation',abs(ap-summary['per_class'][c]['average_precision'])<1e-12)
                aps.append(ap);aucs.append(auc)
            amap[stage]=aps
            check(f'{method}/{stage}: macro AP',abs(statistics.mean(aps)-summary['cumulative_mauprc'])<1e-12)
            pcs=[]
            for c,v in enumerate(aps):
                pos=sum(d['positive'] for (s,i),d in detail.items() if i==c)
                neg=sum(d['negative'] for (s,i),d in detail.items() if i==c)
                pcs.append(PerClassAP(c,v,pos+neg,pos,neg,True,None))
            old_ids=list(range(counts[spec.stage_names[si-1]])) if si else []
            f=statistics.mean(max(amap[p][c] for p in spec.stage_names[:si] if c<len(amap[p]))-aps[c] for c in old_ids) if si else None
            intro={c:s for s in spec.stage_names for c in spec.introduced_class_indices(s)}
            class_bwt=statistics.mean(aps[c]-amap[intro[c]][c] for c in old_ids) if si else None
            grouped_bwt=statistics.mean(statistics.mean(aps[c]-amap[s][c] for c in spec.introduced_class_indices(s)) for s in spec.stage_names[:si]) if si else None
            production_bwt=compute_backward_transfer(spec,[*history,(stage,pcs)]).backward_transfer
            if si:
                check(f'{method}/{stage}: F manual crosscheck',abs(f-summary['average_forgetting'])<1e-12)
                check(f'{method}/{stage}: BWT production crosscheck',abs(grouped_bwt-production_bwt)<1e-12)
            history.append((stage,pcs))
            rows.append({'method':method,'run_id':job['run_id'],'stage':stage,'cumulative_classes':counts[stage],'seed':2027,
                'mAP':statistics.mean(aps),'AUROC':statistics.mean(aucs),'F':f,'BWT':grouped_bwt,'BWT_class_mean':class_bwt,
                'old_mAP':summary['old_mauprc'],'new_mAP':summary['new_mauprc'],'shared_mAP':summary['shared_mauprc'],
                'wall_seconds':status['wall_seconds'],'peak_vram_bytes':status.get('peak_vram_bytes')})
            for r in details:
                support=r['positive']+r['negative'];per_class.append({'method':method,'run_id':job['run_id'],**r,'valid_count':support,'positive_rate':r['positive']/support if support else None})
            # Reuse closeout's AP/AUROC recomputation; independently verify that
            # cohorts and labels agree ACROSS methods as well as across stages.
            pred_path=root/'predictions'/f'test_{stage}.parquet';inputs[str(pred_path)]=sha(pred_path)
            pred=pd.read_parquet(pred_path)
            for source,part in pred.groupby('source'):
                part=part.sort_values('sample_id');ids=part[['sample_id','patient_id']].to_json(orient='values');ih=hashlib.sha256(ids.encode()).hexdigest()
                check(f'{method}/{stage}/{source}: fixed cohort',ih==cohort_refs.setdefault(source,ih))
                masks=np.stack(part.valid_masks).astype(np.uint8);targets=np.stack(part.targets).astype(np.uint8)
                check(f'{method}/{stage}/{source}: class IDs',all(list(c)==list(range(counts[stage])) for c in part.class_ids))
                for c in range(counts[stage]):
                    h=hashlib.sha256(masks[:,c].tobytes()+targets[:,c].tobytes()).hexdigest()
                    check(f'{method}/{stage}/{source}/{c}: fixed labels and masks',h==label_refs.setdefault((source,c),h))
        apmaps[method]=amap
        t0fingerprints.append([(k,v['AP'],v['AUROC']) for k,v in sorted(pcmaps[method,'T0'].items())])
    shared_t0=len(set(initial_states))==1 and all(v==t0fingerprints[0] for v in t0fingerprints)
    diseases=['Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion'];deltas=[]
    for disease in diseases:
        cid=spec.global_classes.index(disease);intro=next(s for s in spec.stage_names if cid in spec.introduced_class_indices(s))
        for method in METHODS:
            for source in SOURCES:
                a,b=pcmaps[method,intro][source,cid],pcmaps[method,'T3'][source,cid]
                assert (a['positive'],a['negative'])==(b['positive'],b['negative'])
                deltas.append({'method':method,'run_id':jobs[method]['run_id'],'class_id':cid,'class_name':disease,'source':source,
                    'introduction_stage':intro,'final_stage':'T3','AP_introduction':a['AP'],'AP_final':b['AP'],'delta_ap_pp':100*(b['AP']-a['AP']),
                    'AUROC_introduction':a['AUROC'],'AUROC_final':b['AUROC'],'delta_auroc_pp':100*(b['AUROC']-a['AUROC']),
                    'positive':a['positive'],'negative':a['negative'],'valid_count':a['positive']+a['negative'],
                    'positive_rate':a['positive']/(a['positive']+a['negative']),'cohort_sha256':cohort_refs[source]})
    check('all six methods and all old shared diseases retained',len(deltas)==48)
    plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42,'svg.fonttype':'none'})
    best=table_figure(out,rows,shared_t0);limits=retention_figure(out,deltas,diseases)
    stage_df=pd.DataFrame(rows);pc_df=pd.DataFrame(per_class);delta_df=pd.DataFrame(deltas)
    stage_df.to_csv(out/'stage_metrics.csv',index=False);pc_df.to_csv(out/'per_class_metrics.csv',index=False);delta_df.to_csv(out/'shared_disease_retention_values.csv',index=False)
    stage_df.to_latex(out/'table_full.tex',index=False,float_format='%.6f')
    try:
        with pd.ExcelWriter(out/'results.xlsx') as writer:
            stage_df.to_excel(writer,sheet_name='Stages',index=False);pc_df.to_excel(writer,sheet_name='Per class-source',index=False);delta_df.to_excel(writer,sheet_name='Retention',index=False)
    except ImportError:pass
    provenance={'status':'PASS','suite':str(suite_path),'code_commit':freeze['git_commit'],'protocol_sha256':spec.protocol_sha256,
        'script_sha256':sha(__file__),'input_sha256':inputs,'T0_merged':shared_t0,'T0_model_hashes':dict(zip(METHODS,initial_states)),
        'x_limits_pp':limits,'checks':CHECKS,'units':'AP/AUROC in CSV fractions; delta columns and figures in percentage points',
        'BWT':'equal mean over prior introduction-stage means; separate BWT_class_mean gives equal old-class weights'}
    (out/'verification.json').write_text(json.dumps(provenance,indent=2)+'\n')
    if Path(__file__).resolve()!= (out/'plot_four_stage.py').resolve():shutil.copyfile(__file__,out/'plot_four_stage.py')
    discord=delta_df[(delta_df.delta_ap_pp*delta_df.delta_auroc_pp)<0]
    notes='''# Four-stage formal results

All six methods use the same frozen protocol and base training budget, seed 2027,
fixed silver test, and last-epoch checkpoints. AP is non-interpolated average
precision; shared diseases average CXR/CT metrics equally before the class macro.
F is signed and compares each old class with its previous best, excluding current.
BWT first averages within each previous introduction stage, then over stages;
BWT_class_mean is provided separately. F and -BWT need not agree.

The four dumbbell panels include every shared disease introduced before T3.
Different diseases experience different numbers of subsequent stages. Consolidation
is first learned at T3, so it has no measured subsequent forgetting and is omitted.
Blue circles: CXR; orange squares: CT. Fixed source cohorts need not be paired
patients. Single-seed point estimates do not establish statistical significance.
CXR's high valid-label prevalence can compress AP differences; inspect AUROC and
support/prevalence in the companion CSV. Institution and label generation also
differ between sources, preventing attribution solely to dimensionality.

Four versus three stages also changes class grouping and exposure. Each method
uses 9,050 / 6,040 / 6,040 / 6,040 updates. See the frozen training_budget.json for
source-specific repetitions. Figure generation does not run model inference.
'''
    notes+='\nT0 merged: '+str(shared_t0)+'. Actual values for every method are in stage_metrics.csv.\n'
    notes+='\nAP and AUROC delta signs differ in '+str(len(discord))+' of 48 cells (including arbitrarily small changes); all are retained:\n\n'+discord[['method','class_name','source','delta_ap_pp','delta_auroc_pp']].to_csv(index=False)
    notes+='\nReproduce: `'+sys.executable+' -B '+str(ROOT/'scripts/plot_four_stage.py')+' --suite '+str(suite_path)+' --output /tmp/mdmcil_fourstage_figures`\n'
    (out/'README.md').write_text(notes)
    print(json.dumps({'status':'PASS','figures':str(out),'T0_merged':shared_t0,'AP_AUROC_sign_disagreements':len(discord),'T3':stage_df[stage_df.stage.eq('T3')].to_dict('records')}))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();main(a.suite,a.output)
