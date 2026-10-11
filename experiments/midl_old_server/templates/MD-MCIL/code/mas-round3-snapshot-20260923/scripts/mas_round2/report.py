"""Dependent CPU report and small evidence ZIP; never loads images or predicts."""
import os
os.environ['CUDA_VISIBLE_DEVICES']=''
import argparse,json,zipfile,hashlib,shutil,sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from evaluate import Evaluator,writecsv

def events(p):return [json.loads(x) for x in p.read_text().splitlines() if x.strip()] if p.exists() else []
def package(study):
    dest=study/'mas_round2_evidence.zip';files=[]
    for part in ['analysis','evidence','configs','queue']:
        files.extend(p for p in (study/part).rglob('*') if p.is_file() and p.suffix in ['.csv','.json','.md','.png','.pdf','.xml','.log','.py'] and p.stat().st_size<10_000_000)
    files.extend(p for p in study.glob('*') if p.suffix in ['.md','.json','.sha256'])
    files.append(study/'initialization/source_hashes.json')
    code=Path(__file__).resolve().parents[2]
    with zipfile.ZipFile(dest,'w',zipfile.ZIP_DEFLATED) as z:
        for p in sorted(set(files)):z.write(p,p.relative_to(study))
        for p in (code/'scripts/mas_round2').glob('*.py'):z.write(p,'reproduction/'+p.name)
        for rel in ['src/remcil/methods/mas_compact.py','src/remcil/training/compact_timing.py','src/remcil/training/runner.py','tests/mechanism/test_compact.py','tests/mechanism/test_round2_evaluation.py']:z.write(code/rel,'reproduction/'+rel)
        assert z.testzip() is None
    sha=hashlib.sha256(dest.read_bytes()).hexdigest();(study/'mas_round2_evidence.zip.sha256').write_text(sha+'  '+dest.name+'\n');return {'path':str(dest),'bytes':dest.stat().st_size,'sha256':sha}

def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--package-only',action='store_true');a=p.parse_args();study=a.study.resolve()
    if a.package_only:print(json.dumps(package(study)));return
    required=['C0','C1','C2','C3','S-CXR','S-CT','S-Both']
    for v in required:assert json.loads((study/'runs'/v/'verification.json').read_text())['status']=='COMPLETED',v
    Evaluator(study).run();st=pd.read_csv(study/'analysis/stage_summary.csv');ret=pd.read_csv(study/'analysis/shared_retention.csv');boot=pd.read_csv(study/'analysis/paired_patient_bootstrap.csv');cost=[];group=[];probes=[]
    for v in required:
        root=study/'runs'/v;tim=events(root/'diagnostics/timing.jsonl');diag=events(root/'diagnostics/compact.jsonl')
        for stage in ['T0','T1','T2','T3']:
            ts=[x for x in tim if x['stage']==stage];co=[x for x in diag if x['event']=='consolidation' and x['stage']==stage]
            if not ts and not co:continue
            row={'run_id':v,'stage':stage,'GPU_binding':1 if v.startswith('S-') else 0,'T0_reused':stage=='T0','timing_scope':'sum all recorded attempts; evaluation includes prediction I/O','CPU_peak_RSS_bytes':max([x['CPU_process_peak_RSS_bytes'] for x in ts],default=0),'GPU_peak_allocated_bytes':max([x['GPU_peak_allocated_bytes'] for x in ts],default=0),'GPU_peak_reserved_bytes':max([x['GPU_peak_reserved_bytes'] for x in ts],default=0)}
            for phase in ['training_loop','consolidation_hook','evaluation_including_prediction_IO','checkpoint_IO']:row[phase+'_seconds']=sum(x['seconds'] for x in ts if x['phase']==phase)
            row['importance_seconds']=sum(x['importance_seconds'] for x in co);row['final_importance_seconds']=row['importance_seconds'] if stage=='T3' else None
            if co:row.update({'minimal_algorithm_bytes':co[-1]['minimal_state_bytes'],**{k+'_bytes':val for k,val in co[-1]['components'].items()}})
            res=root/'reports'/f'resources_{stage}.json'
            if res.exists():row['stage_wall_seconds_this_process']=json.loads(res.read_text())['wall_seconds_this_process']
            status=root/'status.json'
            if status.exists():row['job_wall_seconds_last_attempt']=json.loads(status.read_text()).get('wall_seconds')
            cost.append(row)
        for x in diag:
            if x['event']=='boundary':group.extend({'run_id':v,'stage':x['stage'],**g} for g in x['groups'])
            if x['event']=='gradient_probe':
                for name,g in {**x['groups'],'all':x['total']}.items():probes.append({'run_id':v,'stage':x['stage'],'step':x['step'],'module':name,**g})
        # Bytes are CPU metadata-derived, never image tensors; mmap prevents loading archives online.
        import torch
        from remcil.methods.mas_compact import tensor_bytes
        d=torch.load(root/'checkpoints/complete_T3.pt',map_location='cpu',mmap=True,weights_only=False)
        for row in cost:
            if row['run_id']==v and row['stage']=='T3':row.update(model_bytes=tensor_bytes(d['model_state_dict']),optimizer_bytes=tensor_bytes(d['optimizer_state_dict']),historical_checkpoint_archive_bytes=sum(x.stat().st_size for x in (root/'checkpoints').rglob('*') if x.is_file()))
        del d
    writecsv(study/'analysis/cost_breakdown.csv',cost);writecsv(study/'analysis/group_statistics.csv',group);writecsv(study/'analysis/gradient_probes.csv',probes)
    table=[]
    for v in required:
        sub=st[(st.run_id==v)&(st.split=='test')];r=sub[sub.stage=='T3'].iloc[0];cr=[x for x in cost if x['run_id']==v];last=next(x for x in cr if x['stage']=='T3');row={'run_id':v,'final_AP':r.cumulative_AP,'final_AUROC':r.cumulative_AUROC,'first_new_AP_stage_mean':sub[sub.stage!='T0'].new_AP.mean(),'final_old_AP':r.old_AP,'signed_F':r.original_signed_F,'stage_mean_BWT':r.original_stage_mean_BWT,'incremental_loop_seconds':sum(x['training_loop_seconds'] for x in cr if x['stage']!='T0'),'incremental_importance_seconds':sum(x['importance_seconds'] for x in cr if x['stage']!='T0'),'minimal_algorithm_bytes':last['minimal_algorithm_bytes'],'model_bytes':last['model_bytes'],'optimizer_bytes':last['optimizer_bytes'],'incremental_stage_wall_seconds':sum(x.get('stage_wall_seconds_this_process',0) for x in cr if x['stage']!='T0'),'job_wall_seconds_last_attempt':last.get('job_wall_seconds_last_attempt')}
        for source in ['native_2d','native_3d']:
            for metric in ['AP','AUROC']:
                q=ret[(ret.run_id==v)&(ret.source==source)&(ret.metric==metric)&(ret.interpretation!='learning_only')];row[source+'_'+metric+'_mean_old_shared_change']=q.change.mean()
        table.append(row)
    writecsv(study/'analysis/main_table.csv',table);df=pd.DataFrame(table);(study/'analysis/main_table.md').write_text(('| '+' | '.join(df.columns)+' |\n| '+' | '.join(['---']*len(df.columns))+' |\n'+'\n'.join('| '+' | '.join('' if x is None or (not isinstance(x,str) and pd.isna(x)) else str(x) if isinstance(x,str) else format(x,'.6f') for x in row)+' |' for row in df.itertuples(index=False,name=None)))+'\n\nMetrics: 0–1; changes also 0–1 (×100 = pp). Seconds and bytes. S entries train only T3, first-new value is T3 only; C entries average T1–T3.\n')
    # Exact cohort hashes must remain stable for every observed test disease/source.
    support=pd.read_csv(study/'analysis/evaluation_by_source.csv');cohort=support[(support.split=='test')&(support.valid>0)].groupby(['source','disease']).cohort_label_patient_sha256.nunique()
    if (cohort>1).any():raise ValueError('test cohort changed across stages or methods')
    writecsv(study/'analysis/cohort_consistency.csv',[{'source':k[0],'disease':k[1],'unique_cohort_label_patient_hashes':int(n)} for k,n in cohort.items()])
    # Three compact figures, not a single overloaded diagnostic canvas.
    fig,ax=plt.subplots(figsize=(8,4));d=df[df.run_id.isin(['C0','C1','C2','C3'])];ax.bar(d.run_id,d.final_AP*100);ax.set(ylabel='Final source-balanced mAP (%)');fig.tight_layout();fig.savefig(study/'analysis/main_comparison.png',dpi=180);plt.close(fig)
    for name,methods in [('source_retention',['C0','C1','C2','C3']),('source_intervention',['S-CXR','S-CT','S-Both'])]:
        fig,axes=plt.subplots(2,2,figsize=(13,7),sharex=True)
        for i,metric in enumerate(['AP','AUROC']):
            for j,source in enumerate(['native_2d','native_3d']):
                ax=axes[i,j]
                for v in methods:
                    q=ret[(ret.run_id==v)&(ret.source==source)&(ret.metric==metric)&(ret.interpretation!='learning_only')];ax.plot(q.disease,q.change*100,marker='o',label=v)
                ax.axhline(0,color='grey',lw=.5);ax.set_title(source+' '+metric);ax.set_ylabel('Change (pp)');ax.tick_params(axis='x',rotation=25);ax.legend()
        fig.tight_layout();fig.savefig(study/'analysis'/f'{name}.png',dpi=180);plt.close(fig)
    ambiguity=[]
    for v in ['C1','C2','C3']:
        for stage in ['T2','T3']:
            ratios=[]
            for step in [10,100,6040]:
                x=next((r for r in probes if r['run_id']==v and r['stage']==stage and r['step']==step and r['module']=='all'),None);y=next((r for r in probes if r['run_id']=='C0' and r['stage']==stage and r['step']==step and r['module']=='all'),None)
                if x and y and y['reg_supervised_ratio']:ratios.append(x['reg_supervised_ratio']/y['reg_supervised_ratio'])
            dev=st[(st.split=='dev')&(st.stage==stage)];delta=float(dev[dev.run_id==v].iloc[0].new_AP-dev[dev.run_id=='C0'].iloc[0].new_AP);ambiguity.append({'variant':v,'stage':stage,'probe_ratios_vs_C0':ratios,'new_dev_AP_difference':delta,'calibration_needed_to_disambiguate':sum(x<.25 or x>4 for x in ratios)>=2 and delta<-.01,'additional_sequence_registered':False})
    (study/'analysis/strength_ambiguity.json').write_text(json.dumps(ambiguity,indent=2))
    lines=['# MAS 第二轮结果','各结果为一个训练 seed；患者 bootstrap 仅衡量固定模型的测试样本不确定性，区间覆盖零不证明等效。','\n## 观察与支持的解释']
    base=df[df.run_id=='C0'].iloc[0]
    for v in ['C1','C2','C3']:
        x=df[df.run_id==v].iloc[0];lines.append(f"- {v}−C0：最终 AP {(x.final_AP-base.final_AP)*100:+.4f} pp，AUROC {(x.final_AUROC-base.final_AUROC)*100:+.4f} pp，首次新类 AP {(x.first_new_AP_stage_mean-base.first_new_AP_stage_mean)*100:+.4f} pp；必要算法状态 {int(x.minimal_algorithm_bytes)} vs {int(base.minimal_algorithm_bytes)} bytes；loop {x.incremental_loop_seconds:.2f} vs {base.incremental_loop_seconds:.2f} s；重要性 {x.incremental_importance_seconds:.2f} vs {base.incremental_importance_seconds:.2f} s。")
        q=boot[(boot.method==v)&(boot.reference=='C0')&(boot.contrast=='final_difference')&(boot.source=='hierarchical_macro')]
        for _,b in q.iterrows():lines.append(f"  {b.metric} 差值患者95%区间 [{b.CI95_low*100:.4f}, {b.CI95_high*100:.4f}] pp。")
        for source in ['native_2d','native_3d']:lines.append(f"  {source} 旧共享病 AUROC 平均保持差 {(x[source+'_AUROC_mean_old_shared_change']-base[source+'_AUROC_mean_old_shared_change'])*100:+.4f} pp；逐病最终值、首次值及区间见 CSV，平均不能掩盖个别损失。")
    lines+=['\n## 来源干预','S 三支仅替换 T2 末共享主干的一次重要性增量；T0/T1保护仍在。下列区间不能解释为成像维度本身的纯因果效应。']
    for _,b in boot[(boot.method.str.startswith('S-'))&(boot.contrast=='retention_difference')].iterrows():lines.append(f"- {b.method}−{b.reference}, {b.source}/{b.disease}/{b.metric}: {b.estimate*100:+.4f} pp, 95% [{b.CI95_low*100:.4f}, {b.CI95_high*100:.4f}]。")
    lines+=['\n## 尚未排除与下一步','C1/C2仍有重要性反向成本；只减少持久统计。C3固定日程并不匹配动态方向强度；strength_ambiguity.json 按训练/dev预定规则标记解释歧义，不用test追调。','高阳性率CXR的AP应与常数AP基线、少量阴性和AUROC区间一起读。全局提高且某病来源损失仍支持原motivation：来源识别能力必须分别核对。','当前单seed、单协议和单来源边界尚不能选出可靠通用简化方案。最多保留C1作为下一轮跨协议/共同新seed验证候选，前提是逐来源新类和最终能力均无实质损害；本轮不自动扩展。']
    (study/'findings.md').write_text('\n'.join(lines)+'\n');(study/'missing_data.md').write_text('# Remaining limitations\nAll seven registered formal result sets are complete. Historical unrecorded training gradients and WRU stepwise exposure cannot be reconstructed; no fabricated trajectories. Single training seed; bootstrap covers test sampling only. No optional strength calibration was run; consult strength_ambiguity.json. Evaluation timing includes prediction I/O; no finer separation is claimed.\n');bundle=package(study);(study/'analysis/completion.json').write_text(json.dumps({'status':'COMPLETED','variants':required,'bundle':bundle},indent=2))
if __name__=='__main__':main()
