#!/usr/bin/env python3
"""Saved standard evaluator outputs -> editable CSV and paginated PNG/PDF.
Never selects hyperparameters, methods, thresholds or checkpoints.
"""
import argparse,hashlib,json,os,statistics
from pathlib import Path
os.environ.setdefault('MPLCONFIGDIR','/tmp/additional_baselines_mpl')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from remcil.protocol import ProtocolSpec
from remcil.evaluation.average_precision import PerClassAP
from remcil.evaluation.cil_metrics import compute_backward_transfer

def read(p):return json.loads(Path(p).read_text())
def write(p,d):Path(p).write_text(json.dumps(d,indent=2)+'\n')

def main(suite):
    spec=read(suite/'suite.json');out=suite/'results';out.mkdir(exist_ok=True)
    rows=[];class_rows=[];deltas=[];resources=[];statuses=[]
    for job in spec['jobs']+spec['comparison_jobs']:
        root=Path(job['run_root']);status=read(root/'status.json') if (root/'status.json').exists() else {'status':'NOT_COMPLETED'}
        statuses.append({'id':job['id'],'protocol':job['protocol'],'method':job['method'],'status':status['status'],'new':job['new']})
        if status['status']!='COMPLETED':continue
        manifest=read(root/'run_manifest.json');protocol=ProtocolSpec.from_dict(manifest['protocol_snapshot'])
        reports={s:read(root/'reports'/f'stage_{s}.json') for s in protocol.stage_names}
        history=[]
        for stage,report in reports.items():
            summary=report['evaluation'];pcs=[]
            for item in summary['per_class']:
                c=item['class_index'];v=item['average_precision']
                pcs.append(PerClassAP(c,v,0,0,0,v is not None,None))
                for source,ap in item['per_source'].items():
                    class_rows.append({'protocol':job['protocol'],'method':job['method'],'stage':stage,'class_index':c,
                                       'disease':protocol.global_classes[c],'source':source,'AP':ap})
            history.append((stage,pcs));bwt=compute_backward_transfer(protocol,history).backward_transfer
            rows.append({'protocol':job['protocol'],'method':job['method'],'stage':stage,'seed':2027,'new':job['new'],
                         'mAP':summary['cumulative_mauprc'],'F':summary['average_forgetting'],'BWT':bwt,
                         'old_mAP':summary['old_mauprc'],'new_mAP':summary['new_mauprc'],
                         'model_sha256':report['canonical_model_state_sha256']})
        final=protocol.stage_names[-1]
        for c,name in enumerate(protocol.global_classes):
            intro=next(s for s in protocol.stage_names if c in protocol.introduced_class_indices(s))
            if intro==final:continue  # newly introduced final classes have no retention evidence
            at_intro=next(v for v in reports[intro]['evaluation']['per_class'] if v['class_index']==c)
            at_final=next(v for v in reports[final]['evaluation']['per_class'] if v['class_index']==c)
            if not at_intro['is_shared']:continue
            for source in protocol.source_names:
                a=at_intro['per_source'].get(source);b=at_final['per_source'].get(source)
                deltas.append({'protocol':job['protocol'],'method':job['method'],'disease':name,'source':source,
                               'introduction_stage':intro,'final_stage':final,'AP_introduction':a,'AP_final':b,
                               'delta_ap_pp':None if a is None or b is None else 100*(b-a)})
        md=manifest['method'];mem=md.get('memory',{})
        resources.append({'protocol':job['protocol'],'method':job['method'],'raw_image_replay':md['uses_replay'],
                          'teacher':md['uses_teacher'],'teacher_tensor_bytes':md.get('teacher_tensor_bytes'),'extra_prediction_parameters':0,'wall_seconds':status.get('wall_seconds'),
                          'peak_vram_bytes':status.get('peak_vram_bytes'),'memory_records':mem.get('records',mem.get('occupancy')),
                          'memory_tensor_bytes':mem.get('tensor_bytes',mem.get('tensor_payload_bytes')),
                          'algorithm_state_bytes':md.get('state_tensor_bytes'),'memory_patients':mem.get('patients'),
                          'memory_native_2d':mem.get('sources',{}).get('native_2d'),'memory_native_3d':mem.get('sources',{}).get('native_3d'),
                          'checkpoint_total_bytes':sum(p.stat().st_size for p in (root/'checkpoints').glob('*.pt')),
                          'T0_hash':reports['T0']['canonical_model_state_sha256'],
                          'T0_policy':'independent full T0' if job['new'] else 'historical run: see original provenance'})
    for filename,data in [('main_table',rows),('per_class_source_AP',class_rows),('shared_disease_retention',deltas),('resources_and_T0',resources),('sequence_status',statuses)]:
        pd.DataFrame(data).to_csv(out/f'{filename}.csv',index=False)
    df=pd.DataFrame(rows);dr=pd.DataFrame(deltas)
    old_methods=[j['method'] for j in spec['comparison_jobs'] if j['protocol']=='four']
    for protocol in ('four','three'):
        for page,methods in [('existing',old_methods),('additional',spec['methods'])]:
            tab=df[(df.protocol==protocol)&df.method.isin(methods)]
            if tab.empty:continue
            stages=['T0','T1','T2','T3'] if protocol=='four' else ['T0','T1','T2']
            data=[]
            for m in methods:
                row=[m]
                for s in stages:
                    t=tab[(tab.method==m)&(tab.stage==s)]
                    for key in ('mAP','F','BWT'):
                        val=t.iloc[0][key] if len(t) else None
                        row.append('N/A' if pd.isna(val) else f'{100*val:.2f}')
                data.append(row)
            fig,ax=plt.subplots(figsize=(15,4.5));ax.axis('off')
            table=ax.table(cellText=data,colLabels=['Method']+[f'{s}\n{k}' for s in stages for k in ('mAP (%)','F (pp)','BWT (pp)')],loc='center',cellLoc='center')
            table.auto_set_font_size(False);table.set_fontsize(9);table.scale(1,1.8)
            ax.set_title(f'{protocol}-stage | {page} methods | seed 2027 | actual T0 for each method',pad=20)
            fig.tight_layout()
            for ext in ('png','pdf'):fig.savefig(out/f'{protocol}_{page}_main_table.{ext}',dpi=220)
            plt.close(fig)
            delta=dr[(dr.protocol==protocol)&dr.method.isin(methods)]
            diseases=list(dict.fromkeys(delta.disease));fig,axes=plt.subplots(2,2,figsize=(13,8),squeeze=False)
            vals=delta.delta_ap_pp.dropna();lim=(min(-2,vals.min()-3),max(2,vals.max()+3))
            for ax,disease in zip(axes.flat,diseases):
                panel=delta[delta.disease==disease]
                for i,m in enumerate(methods):
                    pts=[]
                    for source,color,marker in [('native_2d','#0072B2','o'),('native_3d','#D55E00','s')]:
                        part=panel[(panel.method==m)&(panel.source==source)]
                        v=part.iloc[0].delta_ap_pp if len(part) else float('nan');pts.append(v)
                        ax.scatter(v,i,color=color,marker=marker,zorder=3)
                    ax.plot(pts,[i,i],color='#999999',zorder=1)
                ax.axvline(0,color='gray',lw=.8);ax.set_yticks(range(len(methods)),methods);ax.invert_yaxis();ax.set_xlim(lim)
                ax.set_title(disease);ax.set_xlabel('AP change from introduction to final stage (pp)')
            for ax in list(axes.flat)[len(diseases):]:ax.set_visible(False)
            fig.suptitle(f'{protocol}-stage | {page} | CXR blue circles / CT orange squares\nAll eligible shared diseases; final-stage introductions excluded')
            fig.tight_layout()
            for ext in ('png','pdf'):fig.savefig(out/f'{protocol}_{page}_retention.{ext}',dpi=220)
            plt.close(fig)
    completed=sum(s['new'] and s['status']=='COMPLETED' for s in statuses)
    report=f'''# Additional baselines, seed 2027\n\nNew complete sequences: {completed}/12. Fixed-seed first adaptations; no multi-seed significance claim.\n\nMethods: SI, A-GEM, ER-MIR, RCLP, RebLL (AKD+OR), RLDAM+WRU. HCP was replaced before experiments because critical details could not be established and the frozen prediction module was restrictive. See paper_to_code.md and compatibility evidence.\n\nAll methods use the shared native-dimensional model and production evaluator. Different objectives require independent T0. Public initialization is scratch, matching the server, not ImageNet. Images/volumes share one global disease vector. Historical comparisons retain their own original T0 and budgets; they are not asserted to have identical T0.\n\nMain tables include every stage. F is forgetting, not F1; BWT is the production evaluator's introduction-stage-grouped measure. Retention plots include every shared disease that has a later stage. No disease is removed based on its result. RCLP thresholds use only its class-introduction development split. No locked test selection.\n\nCSV files are editable and this script regenerates PNG/PDF from the saved evaluator outputs. All jobs, errors, start/end timestamps and resource records remain in the shared scheduler and individual run directories.\n'''
    (out/'README.md').write_text(report)
    write(out/'completion.json',{'status':'COMPLETED' if completed==12 else 'INCOMPLETE','completed_sequences':completed,'expected_sequences':12})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True);main(p.parse_args().suite)
