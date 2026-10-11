"""Rebuild official U/S metrics, descriptive differences and patient bootstrap."""
import argparse,csv,json,math,hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from separate import sha
from remcil.training.runner import RunPlan,_write_json
from remcil.data.batch import BatchProvenance
from remcil.evaluation.predictions import SourcePredictions,StagePredictions
from remcil.evaluation.stage_report import evaluate_stage
from remcil.evaluation.cil_metrics import compute_backward_transfer
from remcil.evaluation.average_precision import compute_per_class_ap
from remcil.evaluation.auroc import compute_per_class_auroc

ROOT=Path('@WORKSPACE@/MD-MCIL/independent_runs/unified_vs_separate_20260919')

def csvout(path,rows,columns=None):
    pd.DataFrame(rows,columns=columns).to_csv(path,index=False)

def prediction(frame,source):
    f=frame[frame.source==source].sort_values('sample_id');n=len(f)
    provenance=BatchProvenance(tuple(f.sample_id),tuple(f.patient_id),tuple(f.sample_id),tuple(f.source),tuple(f.stage),tuple(f.split))
    return SourcePredictions(source,torch.tensor(np.stack(f.logits),dtype=torch.float64),torch.tensor(np.stack(f.targets),dtype=torch.float64),torch.tensor(np.stack(f.valid_masks),dtype=torch.bool),provenance)

def mvalue(values):return float(np.mean(values)) if values and all(v is not None and np.isfinite(v) for v in values) else None

def final_bootstrap(spec,u,s,method,protocol):
    h=hashlib.sha256()
    for frame in (u,s):
        frame=frame.sort_values(['source','sample_id'])
        h.update('|'.join(frame.sample_id).encode());h.update('|'.join(frame.patient_id).encode())
        for col in ('logits','targets','valid_masks'):h.update(np.stack(frame[col]).tobytes())
    fingerprint=h.hexdigest();cache=ROOT/'evidence'/f'bootstrap_{protocol}_{method}.json'
    if cache.exists():
        saved=json.loads(cache.read_text())
        if saved['input_sha256']==fingerprint:return saved['rows']
    rng=np.random.default_rng(20270919);source_draws={};rows=[]
    for source in spec.source_names:
        a=u[u.source==source].sort_values('sample_id').reset_index(drop=True);b=s[s.source==source].sort_values('sample_id').reset_index(drop=True)
        assert a.sample_id.tolist()==b.sample_id.tolist() and a.patient_id.tolist()==b.patient_id.tolist()
        za=np.stack(a.logits);zb=np.stack(b.logits);target=np.stack(a.targets);mask=np.stack(a.valid_masks)
        assert np.array_equal(target,np.stack(b.targets)) and np.array_equal(mask,np.stack(b.valid_masks))
        patients=a.patient_id.unique();groups=[np.flatnonzero(a.patient_id.to_numpy()==p) for p in patients];draws=[]
        for _ in range(1000):
            ids=np.concatenate([groups[i] for i in rng.integers(0,len(groups),len(groups))])
            pa=compute_per_class_ap(torch.tensor(za[ids]),torch.tensor(target[ids]),torch.tensor(mask[ids]))
            pb=compute_per_class_ap(torch.tensor(zb[ids]),torch.tensor(target[ids]),torch.tensor(mask[ids]))
            draws.append([x.average_precision-y.average_precision if x.defined and y.defined and x.num_negative>0 and y.num_negative>0 else np.nan for x,y in zip(pa,pb)])
        source_draws[source]=np.array(draws)
        cols=spec.evaluation_class_indices(spec.stage_names[-1],source)
        vals=source_draws[source][:,list(cols)].mean(1)
        rows.append(interval(protocol,method,source,vals))
    combined=np.stack([np.stack([source_draws[g][:,c] for g in spec.sources_supervising(spec.global_classes[c])]).mean(0) for c in range(len(spec.global_classes))]).mean(0)
    rows.append(interval(protocol,method,'system',combined));_write_json(cache,{'input_sha256':fingerprint,'rows':rows});return rows

def interval(protocol,method,source,values):
    valid=values[np.isfinite(values)]
    return {'protocol':protocol,'method':method,'source':source,'delta':'U-S final AP','lower_95':np.quantile(valid,.025) if len(valid) else None,
        'upper_95':np.quantile(valid,.975) if len(valid) else None,'valid_replicates':len(valid),'replicates':1000,'unit':'patient_cluster','training_seed_uncertainty':False}

def main(require_complete=False):
    torch.set_num_threads(1);suite=json.loads((ROOT/'suite.json').read_text());out=ROOT/'results';out.mkdir(exist_ok=True)
    raw=[];caps=[];gh=[];cis=[];final_frames={};complete=True
    for protocol in ('four','three'):
        plan=RunPlan.from_json(ROOT/'plans'/f'{protocol}.json');spec=plan.spec
        for method in ('vanilla','mas','joint'):
            for system in ('U','S-full'):
                hist=[];last_summary=None;frames={}
                refs=[r for r in suite['references'] if r['protocol']==protocol and r['method']==method]
                jobs=[j for j in suite['jobs'] if j['protocol']==protocol and j['method']==method]
                if system=='S-full' and not jobs:continue
                stages=[spec.stage_names[-1]] if method=='joint' else spec.stage_names
                for stage in stages:
                    paths=[Path(refs[0]['run_root'])/'predictions'/f'test_{"matched" if method=="joint" else stage}.parquet'] if system=='U' else [Path(j['run_root'])/'predictions'/f'test_{stage}.parquet' for j in jobs]
                    if not paths or any(not p.exists() for p in paths):
                        if system=='S-full':complete=False
                        caps.append({'protocol':protocol,'method':method,'system':system,'stage':stage,'status':'PENDING'});continue
                    frame=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True);frames[stage]=frame
                    pred=StagePredictions(stage,tuple((g,prediction(frame,g)) for g in spec.source_names))
                    ev=evaluate_stage(spec,stage,pred,hist if method!='joint' else None);hist.append(ev.history_entry())
                    details={}
                    for source,p in pred:
                        ap=compute_per_class_ap(p.scores,p.targets,p.valid_label_mask);auc=compute_per_class_auroc(p.scores,p.targets,p.valid_label_mask)
                        for c in spec.evaluation_class_indices(stage,source):
                            tau=next(t for t in spec.stage_names if c in spec.supervised_class_indices(t,source)) if hasattr(spec,'supervised_class_indices') else next(t for t in spec.stage_names if spec.global_classes[c] in spec.supervised_classes(t,source))
                            row={'protocol':protocol,'system':system,'method':method,'stage':stage,'class_id':c,'class_name':spec.global_classes[c],'source':source,'tau':tau,
                                'AP':ap[c].average_precision if ap[c].defined else None,'AUROC':auc[c].auroc if auc[c].defined else None,
                                'positive':ap[c].num_positive,'negative':ap[c].num_negative,'evaluable':ap[c].defined and auc[c].defined,'shared':len(spec.sources_supervising(spec.global_classes[c]))>1}
                            raw.append(row);details[source,c]=row
                    aucs=[mvalue([details[g,c]['AUROC'] for g in spec.sources_supervising(spec.global_classes[c])]) for c in spec.seen_class_indices(stage)]
                    last_summary={'protocol':protocol,'method':method,'system':system,'stage':stage,'status':'COMPLETE','mAP':ev.cumulative_mauprc,'AUROC':mvalue(aucs),
                        'old_mAP':ev.old_mauprc,'new_mAP':ev.new_mauprc,'old_AUROC':mvalue([aucs[c] for c in spec.seen_class_indices(stage) if c not in spec.introduced_class_indices(stage)]),'new_AUROC':mvalue([aucs[c] for c in spec.introduced_class_indices(stage)]),'F':ev.average_forgetting if method!='joint' else None,
                        'BWT':compute_backward_transfer(spec,hist).backward_transfer if method!='joint' else None,
                        'CXR_mAP':dict(ev.per_source_mauprc)['native_2d'],'CT_mAP':dict(ev.per_source_mauprc)['native_3d'],'reference':'offline_joint' if method=='joint' else 'CIL'}
                    caps.append(last_summary)
                if spec.stage_names[-1] in frames:final_frames[protocol,method,system]=frames[spec.stage_names[-1]]
            if (protocol,method,'S-full') in final_frames:
                cis+=final_bootstrap(spec,final_frames[protocol,method,'U'],final_frames[protocol,method,'S-full'],method,protocol)
    df=pd.DataFrame(raw)
    for protocol in ('four','three'):
        spec=RunPlan.from_json(ROOT/'plans'/f'{protocol}.json').spec;final=spec.stage_names[-1]
        for method in ('vanilla','mas','joint'):
            r=df[(df.protocol==protocol)&(df.method==method)]
            for _,u in r[(r.system=='U')&(r.stage==final)].iterrows():
                ss=r[(r.system=='S-full')&(r.stage==final)&(r.class_id==u.class_id)&(r.source==u.source)]
                def first(system):
                    v=r[(r.system==system)&(r.stage==u.tau)&(r.class_id==u.class_id)&(r.source==u.source)]
                    return float(v.iloc[0].AP) if len(v) and bool(v.iloc[0].evaluable) else None
                af=first('U') if method!='joint' else None;bf=first('S-full') if method!='joint' else None
                sf=float(ss.iloc[0].AP) if len(ss) and bool(ss.iloc[0].evaluable) else None
                du=float(u.AP)-af if af is not None and u.tau!=final else None;ds=sf-bf if sf is not None and bf is not None and u.tau!=final else None
                gh.append({'protocol':protocol,'method':method,'class_name':u.class_name,'source':u.source,'shared':u.shared,'tau':u.tau,'U_first':af,'S_first':bf,'U_final':u.AP,'S_final':sf,
                    'G':float(u.AP)-sf if sf is not None and u.evaluable else None,'D_U':du,'D_S':ds,'H':du-ds if du is not None and ds is not None else None,
                    'retention_status':'N/A_final_introduction' if u.tau==final else ('N/A_joint' if method=='joint' else ('COMPLETE' if ds is not None else 'PENDING'))})
    csvout(out/'all_class_source_stage.csv',raw);csvout(out/'capability_table.csv',caps);csvout(out/'final_and_retention_differences.csv',gh);csvout(out/'paired_patient_bootstrap.csv',cis)
    resource=pd.read_csv(ROOT/'system_resources.csv');new=[]
    for job in suite['jobs']:
        for path in sorted((Path(job['run_root'])/'resources').glob('*.json')):
            r=json.loads(path.read_text());new.append({'protocol':job['protocol'],'system':'S-full','method':job['method'],'source':job['source'],**{k:v for k,v in r.items() if k!='totals'},'training_gpu_hours':(json.loads((Path(job['run_root'])/'status.json').read_text())['totals']['wall_seconds'] if r['stage']==('T3' if job['protocol']=='four' else 'T2') else r['totals']['wall_seconds'])/3600})
    if new:
        fresh=pd.DataFrame(new);keys=['protocol','system','method','stage','source']
        profile_cols=[c for c in resource if '_batch' in c or c.startswith('profile_')]
        if profile_cols:fresh=fresh.merge(resource[keys+profile_cols],on=keys,how='left',validate='one_to_one')
        resource=pd.concat([resource[resource.system=='U'],fresh],ignore_index=True)
    for job in suite['jobs']:
        attempts=list((ROOT.parent/'coordination_20260919/logs').glob(job['id']+'.attempt*.result.json'))
        if attempts:
            total=sum(json.loads(p.read_text()).get('wall_seconds',0) for p in attempts)
            idx=(resource.protocol==job['protocol'])&(resource.system=='S-full')&(resource.method==job['method'])&(resource.source==job['source'])&(resource.stage==('T3' if job['protocol']=='four' else 'T2'))
            resource.loc[idx,'training_gpu_hours']=total/3600
            resource.loc[idx,'training_time_kind']='measured_scheduler_reserved_GPU_time_including_attempts'
    resource.to_csv(ROOT/'system_resources.csv',index=False)
    tables=[]
    for protocol in ('four','three'):
        final='T3' if protocol=='four' else 'T2'
        for method in ('vanilla','mas','joint'):
            for system in ('U','S-full'):
                rows=resource[(resource.protocol==protocol)&(resource.method==method)&(resource.system==system)&(resource.stage==final)]
                expected=1 if system=='U' else 2
                tables.append({'protocol':protocol,'method':method,'system':system,'status':'MEASURED' if len(rows)==expected else 'PENDING',
                    **{k:rows[k].sum(min_count=expected) if k in rows else None for k in ('parameters','weight_file_bytes','optimizer_payload_bytes','mas_payload_bytes','resume_file_bytes','training_gpu_hours')}})
    profiles=out/'inference_profiles.csv'
    if profiles.exists():
        pf=pd.read_csv(profiles)
        for row in tables:
            if row['protocol']!='four':continue
            for source in ('native_2d','native_3d'):
                rr=pf[(pf.system==row['system'])&(pf.method==row['method'])&(pf.source==source)]
                for _,v in rr.iterrows():
                    for key in ('latency_p50_ms','throughput_cases_per_second','peak_vram_bytes'):
                        row[f'{source}_batch{int(v.batch)}_{key}']=v[key]
    csvout(out/'resource_table.csv',tables)
    capability=pd.DataFrame(caps);rt=pd.DataFrame(tables)
    fig,ax=plt.subplots(figsize=(6.5,4.2))
    colors={'vanilla':'#4477AA','mas':'#228833','joint':'#CC6677'}
    for method,color in colors.items():
        points=[]
        for system,marker in [('U','o'),('S-full','s')]:
            a=capability[(capability.protocol=='four')&(capability.method==method)&(capability.system==system)&(capability.stage=='T3')]
            b=rt[(rt.protocol=='four')&(rt.method==method)&(rt.system==system)]
            if len(a) and len(b) and a.iloc[0].status=='COMPLETE' and b.iloc[0].status=='MEASURED':
                x=b.iloc[0].parameters/1e6;y=a.iloc[0].mAP*100;points.append((x,y));ax.scatter(x,y,color=color,marker=marker,label=f'{system} {method}'+(' (offline)' if method=='joint' else ''))
        if len(points)==2:ax.plot(*zip(*points),color=color,alpha=.7)
    if not complete:ax.text(.98,.02,'S-full: waiting for predecessor batches',transform=ax.transAxes,ha='right',fontsize=8)
    ax.set(xlabel='System deployment parameters (millions)',ylabel='Final disease-balanced AP (%)');ax.legend(fontsize=8);fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'capacity_vs_parameters.{ext}',dpi=220)
    plt.close(fig)
    gd=pd.DataFrame(gh);fig,axes=plt.subplots(2,2,figsize=(10,7),sharex=True)
    for col,method in enumerate(('vanilla','mas')):
        rr=gd[(gd.protocol=='four')&(gd.method==method)&gd.shared].copy();labels=[f'{r.class_name} / {"CXR" if r.source=="native_2d" else "CT"}' for r in rr.itertuples()]
        for row,field in enumerate(('G','H')):
            ax=axes[row,col];ax.axvline(0,color='black',lw=.8);ax.set_yticks(range(len(rr)),labels,fontsize=7);ax.invert_yaxis()
            for i,(_,r) in enumerate(rr.iterrows()):
                v=r[field]
                if pd.notna(v):ax.scatter(v*100,i,color=colors[method])
                else:ax.text(0,i,' N/A' if field=='H' and r.tau=='T3' else ' pending',fontsize=7,va='center')
            ax.set_title(f'{method}: {field} (U-S, percentage points)',fontsize=10)
    fig.tight_layout()
    for ext in ('png','pdf'):fig.savefig(out/f'shared_disease_source_differences.{ext}',dpi=220)
    plt.close(fig)
    lines=['# 为什么不分别训练：证据状态','',f'八个新训练作业的配对结果完整：{complete}。历史 U 已按官方 evaluator 从保存预测重算；S 缺失时不推断收益。','',
      '当前可用的最终能力（AP，按疾病内合法来源再跨疾病平均）：','', '| 协议 | 更新 | U | S-full |','|---|---|---:|---:|']
    for protocol in ('four','three'):
        for method in ('vanilla','mas','joint'):
            vals={}
            for system in ('U','S-full'):
                a=capability[(capability.protocol==protocol)&(capability.method==method)&(capability.system==system)&(capability.stage==('T3' if protocol=='four' else 'T2'))]
                vals[system]=f'{a.iloc[0].mAP*100:.3f}%' if len(a) and a.iloc[0].status=='COMPLETE' else '待运行/不在附加范围'
            lines.append(f'| {protocol} | {method} | {vals["U"]} | {vals["S-full"]} |')
    lines+=['','统一与分别建模的最终差异 G 和保持差异 H 必须同时解释；初学差、少忘一点不能称能力更好。最后阶段新增类别不提供后续保持证据。Joint 仅为原监督并集的离线参照，不是有限历史访问方法。',
      '', '本轮从头初始化实际为 scratch。历史 T0 不同，尤其 GPU 组间的数值轨迹差异；不把同 seed 当成同 T0。S 拆出原 0.5 来源损失与相同曝光；独立 AdamW/MAS 状态改变优化路径。CXR 无效输出在 S 的 MAS 中剔除，输出数量差异仍是限制。',
      '', '参数/FP32 导出字节为 CPU 实测；尚无 S 诊断证据时，只能说明设计容量，不能证明统一的资源—能力折中更好。历史 GPU 利用率、训练梯度与未记分项耗时不能恢复。新 profile 是新测量，不能冒充历史日志。',
      '', '论文目前应保留“统一模型是一种可检验的系统选择”，不能声称比分别建模普遍更准、更快、节省固定 50%，或证明学习了通用病理表征。允许 S 更合适；未测人力维护成本。单 seed bootstrap 只反映固定模型的患者测试抽样波动。']
    if complete:
        lines+=['','## 本轮配对观察','']
        for method in ('vanilla','mas','joint'):
            vals=capability[(capability.protocol=='four')&(capability.method==method)&(capability.stage=='T3')].set_index('system')
            lines.append(f'- {method} 最终 U-S = {(vals.loc["U","mAP"]-vals.loc["S-full","mAP"])*100:.3f} 个百分点；具体正负疾病来源见完整 G/H 表和图。')
    if complete:
        gaps={}
        for method in ('vanilla','mas','joint'):
            vals=capability[(capability.protocol=='four')&(capability.method==method)&(capability.stage=='T3')].set_index('system')
            gaps[method]=float(vals.loc['U','mAP']-vals.loc['S-full','mAP'])
            for source,field in [('CXR','CXR_mAP'),('CT','CT_mAP')]:
                lines.append(f"- {method}/{source} 来源内宏 AP 差 {(vals.loc['U',field]-vals.loc['S-full',field])*100:.3f} 个百分点；这项不替代疾病平衡主汇总。")
            cells=gd[(gd.protocol=='four')&(gd.method==method)&gd.G.notna()]
            lines.append(f"- {method} 可评价疾病—来源单元：U 较高 {int((cells.G>0).sum())} 个，较低 {int((cells.G<0).sum())} 个。")
            for title,selected in [('损失最大的单元',cells.nsmallest(3,'G')),('收益最大的单元',cells.nlargest(3,'G'))]:
                descriptions=[]
                for r in selected.itertuples():
                    keep=f'H={r.H*100:.3f}' if pd.notna(r.H) else 'H 不适用'
                    first=f'首次 U/S={r.U_first*100:.3f}/{r.S_first*100:.3f}' if pd.notna(r.U_first) and pd.notna(r.S_first) else '首次能力不适用'
                    descriptions.append(f'{r.class_name}/{r.source}: G={r.G*100:.3f}, {keep}, {first}')
                lines.append(f"- {method} {title}（百分点；完整单元均在附表）："+'；'.join(descriptions))
        lines.append(f"- G_MAS-G_Joint={(gaps['mas']-gaps['joint'])*100:.3f} 个百分点；离线信息/优化预算不同，这不是纯遗忘因果量。")
        if gaps['vanilla']<0 and gaps['mas']>gaps['vanilla']:
            lines.append('MAS 下 U 相对 S 的能力缺口比 Vanilla 小；需结合初学 AP、H、固定强度与硬件差异解释，不能据此证明某个新算法必需。')
        elif gaps['mas']<0:
            lines.append('MAS 下统一模型仍存在诊断损失；必须明确列出受损来源/疾病，参数节约不自动抵销该损失。')
        elif gaps['mas']>0:
            lines.append('MAS 下观察到 U 的能力收益；这提示共享训练可能有益，但单 seed 系统比较不足以证明跨模态通用病理特征。')
        for method in ('vanilla','mas','joint'):
            rr=rt[(rt.protocol=='four')&(rt.method==method)].set_index('system')
            if set(rr.index)=={'U','S-full'}:
                for field,title in [('parameters','参数'),('weight_file_bytes','FP32 部署文件字节'),('mas_payload_bytes','实际 MAS 状态字节'),('training_gpu_hours','记录的 GPU-hours')]:
                    u=rr.loc['U',field];ss=rr.loc['S-full',field]
                    if pd.notna(u) and pd.notna(ss):lines.append(f'- {method} {title} U/S：{u:.4g}/{ss:.4g}；训练时间历史与新测口径差异见资源表。')
        if (out/'inference_profiles.csv').exists():
            pf=pd.read_csv(out/'inference_profiles.csv')
            for method in ('vanilla','mas','joint'):
                for source in ('native_2d','native_3d'):
                    rr=pf[(pf.method==method)&(pf.source==source)&(pf.batch==1)].set_index('system')
                    lines.append(f"- {method}/{source} 同卡新测单例 p50 延迟 U/S：{rr.loc['U','latency_p50_ms']:.3f}/{rr.loc['S-full','latency_p50_ms']:.3f} ms；每请求只调用对应模型。")
        lines.append('论文结论只适用于这两个冻结协议、backbone、曝光预算和 seed；没有等总参数 S-budget 实验，不能扩展为优于所有等预算独立方案。')
    structural=pd.read_csv(ROOT/'evidence/structural_capacities.csv')
    r=structural[(structural.protocol=='four')&(structural.stage=='T3')].iloc[0]
    lines.append(f"\nCPU 结构计数：最终 U={int(r.U_parameters):,} 参数，S-full={int(r.S_full_parameters):,} 参数；仅就该实际架构计数，U 少 {(1-r.U_parameters/r.S_full_parameters)*100:.2f}%。这不是训练/推理加速或诊断等效证据。")
    lines.append('旧三阶段 complete/末阶段 MAS importance 缺失，完整继续训练状态字节不可恢复；资源表保留 available 与 complete 的区别。')
    (ROOT/'unified_vs_separate_findings.md').write_text('\n'.join(lines)+'\n')
    _write_json(out/'completion.json',{'status':'COMPLETED' if complete else 'WAITING_FOR_PREDECESSORS','all_pairs_complete':complete,'no_gpu_used_by_report':True})
    if require_complete and not complete:raise RuntimeError('paired results missing')
    print(json.dumps({'complete':complete,'class_source_rows':len(raw),'capability_rows':len(caps)}))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--require-complete',action='store_true');a=p.parse_args();main(a.require_complete)
