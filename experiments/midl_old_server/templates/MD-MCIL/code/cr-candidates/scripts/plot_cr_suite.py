#!/usr/bin/env python3
"""All candidates, failures and fixed-source trajectories; no test-based selection."""
import argparse,json,math,os,shutil,statistics
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/mdmcil_cr_matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np
import pandas as pd
from remcil.protocol import ProtocolSpec
from remcil.compensation.visibility import first_open
from remcil.evaluation.cell_metrics import cell_metrics
from cr_suite_support import read,sha
METHODS=['vanilla','er','lwf','ewc','mas','derpp','cr_mean','cr_moment','cr_scale']
LABEL={'vanilla':'Vanilla','er':'ER','lwf':'LwF','ewc':'EWC','mas':'MAS','derpp':'DER++','cr_mean':'CR-Mean','cr_moment':'CR-Moment','cr_scale':'CR-Scale','joint':'Joint (matched)','joint_extra':'Joint (extra)'}
COLORS={'native_2d':'#0072B2','native_3d':'#D55E00'};MARKERS={'native_2d':'o','native_3d':'s'}


def save(fig,out,name):
    for ext in ['png','pdf','svg']:fig.savefig(out/f'{name}.{ext}',dpi=330,bbox_inches='tight',facecolor='white')
    plt.close(fig)


def aggregate(spec,stage,records):
    lookup={(r['class_id'],r['source']):r for r in records};maps={}
    for c in spec.seen_class_indices(stage):
        maps[c]={k:statistics.mean(lookup[c,g][k] for g in spec.sources_supervising(spec.global_classes[c])) for k in ['AP','AUROC']}
    old=set(spec.seen_class_indices(stage))-set(spec.introduced_class_indices(stage));new=set(spec.introduced_class_indices(stage))
    return {'mAP':statistics.mean(v['AP'] for v in maps.values()),'AUROC':statistics.mean(v['AUROC'] for v in maps.values()),
            **{f'{label}_{metric}':statistics.mean(maps[c][key] for c in cs) if cs else None
                for label,cs in [('old',old),('new',new)] for metric,key in [('mAP','AP'),('AUROC','AUROC')]}},maps


def original_forgetting(spec,stage,history):
    t=spec.stage_index(stage)
    if not t:return None,None,None
    old=set(spec.seen_class_indices(t-1));current=history[t]
    intro={c:i for i,s in enumerate(spec.stage_names) for c in spec.introduced_class_indices(s)}
    f=statistics.mean(max(history[k][c]['AP'] for k in range(intro[c],t))-current[c]['AP'] for c in old)
    class_bwt=statistics.mean(current[c]['AP']-history[intro[c]][c]['AP'] for c in old)
    stage_bwt=statistics.mean(statistics.mean(current[c]['AP']-history[k][c]['AP'] for c in spec.introduced_class_indices(k)) for k in range(t))
    return f,stage_bwt,class_bwt


def table_figure(out,group,spec,rows,statuses):
    rows=pd.DataFrame(rows);columns=[('T0','mAP')]+[(s,m) for s in spec.stage_names[1:] for m in ['mAP','F','BWT']]
    cells=[]
    for method in METHODS:
        values=[]
        for stage,metric in columns:
            part=rows[(rows.method==method)&(rows.stage==stage)] if len(rows) else []
            v=part.iloc[0][metric] if len(part) else None
            values.append('N/A' if v is None or pd.isna(v) else f'{100*v:+.2f}' if metric!='mAP' else f'{100*v:.2f}')
        cells.append(values)
    fig,ax=plt.subplots(figsize=(15,6));ax.axis('off')
    captions=[f'{stage} ({spec.cumulative_head_size(stage)})\n'+('mAP ↑' if metric=='mAP' else ('F_cell ↓' if group=='delayed' else 'F ↓') if metric=='F' else ('BWT_cell ↑' if group=='delayed' else 'BWT ↑')) for stage,metric in columns]
    labels=[LABEL[m]+(' ['+statuses.get(m,'MISSING')+']' if statuses.get(m)!='COMPLETED' else '') for m in METHODS]
    table=ax.table(cellText=cells,rowLabels=labels,colLabels=captions,loc='center',cellLoc='center',colWidths=[.085]*len(columns))
    table.auto_set_font_size(False);table.set_fontsize(9.5);table.scale(1,1.9)
    for (r,c),cell in table.get_celld().items():
        cell.set_edgecolor('#cbd5e1')
        if r==0:cell.set_facecolor('#e8eef8');cell.get_text().set_weight('bold')
        elif r%2:cell.set_facecolor('#f7f9fc')
    for j,(stage,metric) in enumerate(columns):
        entries=rows[rows.stage==stage].dropna(subset=[metric]) if len(rows) else []
        if len(entries):
            best=entries[metric].min() if metric=='F' else entries[metric].max()
            for i,m in enumerate(METHODS):
                found=entries[entries.method==m]
                if len(found) and abs(found.iloc[0][metric]-best)<1e-12:table[i+1,j].get_text().set_weight('bold')
    fig.suptitle(f'{group.title()} protocol | Single seed 2027 | Fixed silver test',fontsize=17,y=.97)
    note='F/BWT are cell-first-supervision metrics; early unopened-source scores measure transfer.' if group=='delayed' else 'F: signed previous best − current, equal old classes. BWT: equal previous introduction stages.'
    fig.text(.5,.08,'mAP: %. F/BWT: percentage points. Negative F is retained. Fixed last-epoch checkpoints.\n'+note+'\nT0 is shown per method. Cross-GPU training and any different T0 hashes are disclosed; bold is descriptive, not significance.',ha='center',fontsize=9)
    save(fig,out,'main_table')


def retention_figure(out,group,frame,own=False):
    if frame.empty:return
    diseases=frame.class_name.drop_duplicates().tolist()
    cols=2;nr=math.ceil(len(diseases)/cols)
    fig,axes=plt.subplots(nr,cols,figsize=(15,5.5*nr),squeeze=False,sharex=True)
    values=frame.delta_AP_pp.dropna().to_numpy()
    if len(values)==0:plt.close(fig);return
    span=max(1.,float(np.ptp(values)));lo=min(0.,float(values.min()))-.18*span-3;hi=max(0.,float(values.max()))+.18*span+3
    for ax,disease in zip(axes.flat,diseases):
        rows=frame[frame.class_name==disease]
        starts=sorted(set(rows.start_stage))
        ax.set_title(disease+' | '+('/'.join(starts) if own else starts[0])+' → '+rows.final_stage.iloc[0],loc='left',weight='bold',fontsize=12)
        ax.set_xlim(lo,hi);ax.set_ylim(len(METHODS)-.4,-.7)
        ax.set_yticks(range(len(METHODS)),[LABEL[m] for m in METHODS]);ax.axvline(0,color='#64748b',ls='--',lw=1)
        ax.spines[['top','right']].set_visible(False);ax.grid(axis='y',alpha=.16)
        for i,method in enumerate(METHODS):
            parts={r.source:r for r in rows[rows.method==method].itertuples()}
            pair=[parts.get(g) for g in COLORS]
            if all(r is not None and pd.notna(r.delta_AP_pp) for r in pair):
                ax.plot([r.delta_AP_pp for r in pair],[i-.12,i+.12],color='#a8afb8',lw=1)
            for j,(g,color) in enumerate(COLORS.items()):
                r=parts.get(g)
                if r is None or pd.isna(r.delta_AP_pp):continue
                y=i+(-.12 if j==0 else .12);v=r.delta_AP_pp
                ax.scatter(v,y,marker=MARKERS[g],color=color,s=37,zorder=3)
                # Vertical separation plus opposite label directions avoids near-tie overlap.
                other=pair[1-j]
                left=other is None or v<other.delta_AP_pp or (v==other.delta_AP_pp and j==0)
                ax.annotate(f'{v:+.1f}',(v,y),xytext=(-7 if left else 7,-2 if j==0 else 2),textcoords='offset points',
                            ha='right' if left else 'left',va='center',fontsize=8.5,color=color)
        ax.set_xlabel('Final AP − reference AP (percentage points)')
    for ax in list(axes.flat)[len(diseases):]:ax.axis('off')
    title=f'{group.title()} | Shared disease retention | seed 2027'
    if group=='delayed':title+=' | '+('source-specific first supervision' if own else 'common start after both sources opened')
    fig.suptitle(title,fontsize=16)
    fig.legend(handles=[Line2D([],[],marker=MARKERS[g],ls='',color=col,label='CXR' if g=='native_2d' else 'CT') for g,col in COLORS.items()],loc='upper center',bbox_to_anchor=(.5,.955),ncol=2)
    fig.text(.5,.018,'Fixed silver test; non-interpolated AP. Negative = decline; positive = improvement.\nDiseases have different retention windows. CXR AP can reflect high positive prevalence; AUROC/supports are saved alongside.\nMissing/failed methods remain listed. Final-stage-only diseases have no forgetting window and are omitted.',ha='center',fontsize=9)
    fig.tight_layout(rect=[0,.09,1,.92]);save(fig,out,'retention_own_tau' if own else 'shared_retention')


def report(suite_path,batch):
    suite=read(suite_path);root=Path(suite['root']);states=read(root/'queue_state.json')['tasks']
    groups=['three','four'] if batch=='A' else ['exposure','delayed']
    summary=[]
    for group in groups:
        spec=ProtocolSpec.from_json(Path(suite['groups'][group])/'protocol.json');tau=first_open(spec)
        out=root/'reports'/group
        if out.exists():raise FileExistsError(f'{out} exists; use a new report directory')
        out.mkdir()
        candidates={t['method']:t for t in suite['tasks'] if t['kind']=='sequence' and t['protocol']==group}
        runs={};statuses={};inputs={};stage_rows=[];perclass=[];retention=[];own=[];allmaps={};allraw={};t0hashes={};resources=[]
        if group in suite['old_suites']:
            original=read(Path(suite['old_suites'][group])/'suite.json')
            runs.update({j['method']:Path(j['run_root']) for j in original['jobs']})
            statuses.update({m:'COMPLETED' for m in runs})
        for m,t in candidates.items():runs[m]=Path(t['run_root']);statuses[m]=states[t['id']]['status']
        for m in METHODS:
            if m not in runs or statuses.get(m)!='COMPLETED':continue
            run=runs[m];history={};rawhistory={}
            for t,s in enumerate(spec.stage_names):
                path=run/'metrics'/f'test_{s}_per_class.json';raw=read(path);inputs[str(path)]=sha(path)
                combined,maps=aggregate(spec,s,raw);history[t]=maps;rawhistory[t]={(r['class_id'],r['source']):r for r in raw}
                f,b,bclass=original_forgetting(spec,s,history);cm=cell_metrics(spec,s,rawhistory)
                saved=read(run/'metrics'/f'test_{s}_summary.json')
                if abs(combined['mAP']-saved['cumulative_mauprc'])>1e-12:raise ValueError('macro recomputation failed')
                if f is not None and abs(f-saved['average_forgetting'])>1e-12:raise ValueError('original forgetting recomputation failed')
                stage_rows.append({'method':m,'protocol':group,'stage':s,'run_id':run.name,**combined,
                    'F':cm['F_cell'] if group=='delayed' else f,'BWT':cm['BWT_cell'] if group=='delayed' else b,
                    'original_F':f,'original_BWT_stage_mean':b,'BWT_class_mean':bclass,'F_cell':cm['F_cell'],'BWT_cell':cm['BWT_cell']})
                for r in raw:
                    c=r['class_id'];g=r['source'];birth=tau.get((c,g))
                    perclass.append({'protocol':group,'method':m,**r,'tau':birth,'before_source_supervision':birth is not None and t<birth,
                                     'positive_rate':r['positive']/(r['positive']+r['negative']) if r['positive']+r['negative'] else None})
            allmaps[m]=history;allraw[m]=rawhistory
            t0hashes[m]=read(run/'reports/stage_T0.json')['canonical_model_state_sha256']
            resources.append({'method':m,**read(run/'status.json'),'run_root':str(run),
                              't0_adopted':(run/'t0_adoption.json').exists(),
                              'archive_bytes':sum(p.stat().st_size for p in run.rglob('*') if p.is_file())})
            final=len(spec.stage_names)-1
            for c in spec.shared_class_indices:
                sources=spec.sources_supervising(spec.global_classes[c]);common=max(tau[c,g] for g in sources)
                if common>=final:continue
                for g in sources:
                    for collection,start,mode in [(retention,common,'common'),(own,tau[c,g],'own_tau')]:
                        a,z=rawhistory[start][c,g],rawhistory[final][c,g]
                        collection.append({'protocol':group,'method':m,'class_id':c,'class_name':spec.global_classes[c],'source':g,
                            'start_stage':spec.stage_names[start],'final_stage':spec.stage_names[-1],'tau':tau[c,g],'reference_rule':mode,
                            'start_AP':a['AP'],'final_AP':z['AP'],'delta_AP_pp':100*(z['AP']-a['AP']),
                            'start_AUROC':a['AUROC'],'final_AUROC':z['AUROC'],'delta_AUROC_pp':100*(z['AUROC']-a['AUROC']),
                            'positive':z['positive'],'negative':z['negative'],'positive_rate':z['positive']/(z['positive']+z['negative'])})
        rows=pd.DataFrame(stage_rows,columns=['method','protocol','stage','run_id','mAP','AUROC','old_mAP','new_mAP','old_AUROC','new_AUROC','F','BWT','original_F','original_BWT_stage_mean','BWT_class_mean','F_cell','BWT_cell'])
        rows.to_csv(out/'stage_metrics.csv',index=False);pd.DataFrame(perclass).to_csv(out/'per_class_trajectories.csv',index=False)
        pd.DataFrame(retention).to_csv(out/'shared_retention.csv',index=False);pd.DataFrame(own).to_csv(out/'retention_own_tau.csv',index=False)
        pd.DataFrame(resources).to_csv(out/'resource_costs.csv',index=False)
        pd.DataFrame([{'method':m,'status':statuses.get(m,'MISSING'),'run_root':str(runs.get(m,'')),'T0_model_hash':t0hashes.get(m)} for m in METHODS]).to_csv(out/'method_status.csv',index=False)
        table_figure(out,group,spec,rows,statuses);retention_figure(out,group,pd.DataFrame(retention))
        if group=='delayed':retention_figure(out,group,pd.DataFrame(own),True)
        rows.to_latex(out/'stage_metrics.tex',index=False,na_rep='N/A',float_format='%.5f')
        try:
            with pd.ExcelWriter(out/'results.xlsx') as writer:
                rows.to_excel(writer,sheet_name='stages',index=False);pd.DataFrame(perclass).to_excel(writer,sheet_name='source_cells',index=False)
        except ImportError:pass
        # Static Joint references are final-only, compatible original protocols only.
        if group in ('three','four'):
            js=read(Path(suite['joint_suite'])/'suite.json');jname='three_stage' if group=='three' else 'four_stage'
            job=next(j for j in js['jobs'] if j['protocol']==jname);jroot=Path(job['run_root'])
            if (jroot/'status.json').exists() and read(jroot/'status.json').get('status')=='COMPLETED':
                joint=[]
                for tag in ['matched','extra_best']:
                    p=jroot/'metrics'/f'test_{tag}_per_class.json'
                    if not p.exists():continue
                    metric,_=aggregate(spec,spec.stage_names[-1],read(p));joint.append({'method':'joint' if tag=='matched' else 'joint_extra',**metric,'F':None,'BWT':None})
                finaltable=pd.concat([rows[rows.stage.eq(spec.stage_names[-1])],pd.DataFrame(joint)],ignore_index=True)
                finaltable.to_csv(out/'final_with_joint.csv',index=False)
                from plot_joint_references import plot_table
                finaltable['label']=finaltable.method.map(LABEL)
                original_cfg=read(job['config'])
                plot_table(finaltable,out,group,original_cfg['matched_steps'])
        discord=[r for r in retention if r['delta_AP_pp']*r['delta_AUROC_pp']<0]
        notes=f'''# {group}: CR candidate report, batch {batch}

All nine methods are retained in status tables; failed/missing results are N/A.
Seed 2027, fixed silver test, fixed final-epoch checkpoints. AP is non-interpolated
average precision; sources are averaged within disease, then diseases equally.
Old/new performance, AUROC, signed original F, stage-mean BWT, class-mean BWT,
and cell-first-supervision metrics are exported separately.

T0 model hashes: {json.dumps(t0hashes,sort_keys=True)}
T0 values are always shown per method; different starts/devices are not hidden.
The four-stage original Vanilla/ER/DER++ use another T0 than LwF/EWC/MAS and CR.
No statistical significance or SOTA claim follows from these single-seed results.

AP and AUROC retention signs disagree in {len(discord)}/{len(retention)} cells.
No candidate was selected or removed using these scores. A weak CR result may
reflect strength, affine extrapolation or the cost of a common head; numerical
failures are recorded separately, not disguised as methodological success.

For P-Delayed, early unopened-source predictions are transfer measurements.
Main retention uses the common first-supervised endpoint; own-tau trajectories
are supplemental. Final-stage-only Consolidation has no forgetting window.
Joint is a final-only empirical reference for compatible original protocols.
'''
        (out/'README.md').write_text(notes);shutil.copyfile(__file__,out/'plot_cr_suite.py')
        _result={'protocol':group,'statuses':statuses,'T0_hashes':t0hashes,'inputs':inputs,'AP_AUROC_disagreements':discord,
                 'main_table':str(out/'main_table.png'),'retention':str(out/'shared_retention.png') if (out/'shared_retention.png').exists() else None}
        (out/'verification.json').write_text(json.dumps(_result,indent=2)+'\n');summary.append(_result)
    (root/'reports'/f'batch_{batch}.json').write_text(json.dumps(summary,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);p.add_argument('--batch',choices=['A','B'],required=True);a=p.parse_args();report(a.suite,a.batch)
