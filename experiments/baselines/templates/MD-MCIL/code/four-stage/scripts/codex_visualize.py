#!/usr/bin/env python3
"""One interface for all methods: population retention + fixed native-input cases."""
import os
for n in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(n,'1')
import sys,pathlib,argparse,json,subprocess,time,shutil,textwrap
ROOT=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'))
import numpy as np,torch,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from remcil.protocol import ProtocolSpec
from remcil.training.checkpoint import load_checkpoint
from remcil.visualization.io import atomic_json,digest,utc,validate_formal_sources
from remcil.training.provenance import append_event
from remcil.visualization.population import metrics
from remcil.visualization.attribution import integrated_gradients,sanity,display,acceptance

COLORS={'native_2d':'#0072B2','native_3d':'#D55E00'}
LABELS={'native_2d':'CXR','native_3d':'CT'}
def load_model(path,spec,device):
    model=load_checkpoint(str(path),spec,expected_kind='canonical').model.to(device);model.eval();model.requires_grad_(False);return model

def calibrate(case_manifest,config,spec,device):
    path=pathlib.Path(config['calibration_file'])
    if path.exists():
        data=json.loads(path.read_text());assert data['case_manifest_sha256']==config['case_manifest_sha256'];assert data.get('quadrature','trapezoid')==config.get('quadrature','trapezoid');assert data.get('integration_steps',32)==config['integration_steps'];assert data['checkpoint_sha256']==digest(config['shared_t0_checkpoint']);return data
    model=load_model(config['shared_t0_checkpoint'],spec,device);scales={}
    for case in case_manifest['cases']:
        x=torch.from_numpy(np.load(case['model_input_path'],allow_pickle=False)).unsqueeze(0).to(device)
        a,_=integrated_gradients(model,x,case['global_class_id'],config['integration_steps'],config.get('quadrature','trapezoid'));positive=a[a>0].detach().cpu().numpy();scales[case['case_id']]=max(float(np.quantile(positive,.995)) if len(positive) else 0,1e-12)
    data={'utc':utc(),'device':str(device),'scales':scales,'rule':config['scale_rule'],'case_manifest_sha256':config['case_manifest_sha256'],'checkpoint_sha256':digest(config['shared_t0_checkpoint']),'quadrature':config.get('quadrature','trapezoid'),'integration_steps':config['integration_steps']};atomic_json(path,data);del model
    return data

def attribution_cases(manifest,config,mapping,spec,out,device):
    calibration=calibrate(manifest,config,spec,device);details=[];arrays={};inputs={}
    (out/'attributions').mkdir(exist_ok=True)
    for case in manifest['cases']:
        assert digest(case['model_input_path'])==case['model_input_sha256'];inputs[case['case_id']]=np.load(case['model_input_path'],allow_pickle=False)
    for stage in spec.stage_names:
        model=load_model(mapping[stage],spec,device)
        for case in manifest['cases']:
            cid=case['case_id'];x=torch.from_numpy(inputs[cid]).unsqueeze(0).to(device)
            expected_rank=5 if case['modality']=='native_3d' else 4;assert x.ndim==expected_rank
            a,info=integrated_gradients(model,x,case['global_class_id'],config['integration_steps'],config.get('quadrature','trapezoid'));check=sanity(model,x,case['global_class_id'],a,config,info['logit'])
            array=a[0,0].cpu().numpy();assert np.isfinite(array).all();path=out/'attributions'/f'{cid}_{stage}_signed.npy';np.save(path,array,allow_pickle=False);arrays[cid,stage]=array
            details.append({'case_id':cid,'stage':stage,'target':case['global_class_id'],'sigmoid_score':float(torch.sigmoid(torch.tensor(info['logit']))),**info,**check,'array_sha256':digest(path)})
        del model
        if device.type=='cuda':torch.cuda.empty_cache()
    report=acceptance(details,config)
    atomic_json(out/'attribution_sanity.json',report);pd.DataFrame([{k:v for k,v in r.items() if not isinstance(v,list)} for r in details]).to_csv(out/'case_scores_and_sanity.csv',index=False)
    return inputs,arrays,details,calibration,report

def draw_image(ax,array,case,attribution=None,vmax=None,config=None):
    source=case['modality'];shown=display(array,source);lo,hi=(-2,2) if source=='native_2d' else (-1000,400)
    ax.imshow(shown,cmap='gray',vmin=lo,vmax=hi,interpolation='nearest')
    if attribution is not None:
        positive=display(np.maximum(attribution,0),source);strength=np.clip(positive/vmax,0,1)
        ax.imshow(positive,cmap=config['color_map'],vmin=0,vmax=vmax,alpha=config['alpha']*strength,interpolation='nearest')
    ax.set_xticks([]);ax.set_yticks([])

def render(population,manifest,inputs,arrays,details,calibration,sanity_report,config,spec,out,method):
    plt.rcParams.update({'font.size':9,'pdf.fonttype':42,'ps.fonttype':42})
    fig=plt.figure(figsize=(18,15),layout='constrained');outer=fig.add_gridspec(2,1,height_ratios=[2,3.4]);A=outer[0].subgridspec(2,5);shared=[c for c in spec.global_classes if len(spec.sources_supervising(c))>1]
    for j,disease in enumerate(shared):
        ax=fig.add_subplot(A[1,j]);raw_ax=fig.add_subplot(A[0,j]);part=population[population.class_name==disease]
        for source in spec.source_names:
            group=part[part.source==source].sort_values('stage_index');x=group.stage_index.to_numpy();y=100*group.delta_AP.to_numpy();ax.plot(x,y,'o-',color=COLORS[source],label=LABELS[source],lw=1.8)
            ax.fill_between(x,100*group.delta_CI_low.to_numpy(),100*group.delta_CI_high.to_numpy(),color=COLORS[source],alpha=.15)
            raw_ax.plot(x,100*group.AP.to_numpy(),'o-',color=COLORS[source],lw=1.8)
            finite=np.flatnonzero(np.isfinite(y))
            if len(finite):k=finite[-1];ax.annotate(f'{y[k]:+.1f}',(x[k],y[k]),xytext=(3,5 if source=='native_2d' else -12),textcoords='offset points',color=COLORS[source],fontsize=8)
        raw_ax.set_ylim(0,100);raw_ax.set_xticks(range(3),spec.stage_names);raw_ax.set_title(textwrap.fill(disease,18));raw_ax.grid(axis='y',alpha=.15)
        if j==0:raw_ax.set_ylabel('AP (%)')
        start=int(part.introduced_index.iloc[0]);ax.axvline(start,color='.65',ls=':',lw=1);ax.axhline(0,color='.5',lw=.7);ax.set_xticks(range(3),spec.stage_names);ax.set_xlim(-.2,2.35);ax.set_ylim(-100,100);ax.set_title(textwrap.fill(disease,18)+(' *low support' if bool(part.low_support.any()) else ''));ax.grid(axis='y',alpha=.15)
        for i in range(start):
            ax.text(i,-87,'N/A',ha='center',color='.5');raw_ax.text(i,8,'N/A',ha='center',color='.5')
        if j==0:ax.set_ylabel('ΔAP from introduction (percentage points)');ax.legend(loc='lower left',fontsize=8)
    B=outer[1].subgridspec(4,4,height_ratios=[2,1,2,1]);passed=sanity_report['passed'];(out/'overlays').mkdir(exist_ok=True)
    for row,case in enumerate(manifest['cases']):
        cid=case['case_id'];original=inputs[cid][0];ax=fig.add_subplot(B[row,0]);draw_image(ax,original,case);ax.set_ylabel(f"{case['target_disease']}\n{LABELS[case['modality']]} | label=1",fontsize=9)
        ax.set_title('Fixed model input' if case['modality']=='native_2d' else 'Fixed axial / coronal / sagittal',fontsize=9)
        for column,stage in enumerate(spec.stage_names,1):
            info=next(r for r in details if r['case_id']==cid and r['stage']==stage);ax=fig.add_subplot(B[row,column]);a=arrays[cid,stage] if passed else None;draw_image(ax,original,case,a,calibration['scales'][cid],config)
            ax.set_title(f"{stage} | sigmoid={info['sigmoid_score']:.3f}"+('' if passed else '\nAttribution withheld: sanity failed'),fontsize=9)
            one,oa=plt.subplots(figsize=(5,5 if case['modality']=='native_2d' else 2));draw_image(oa,original,case,a,calibration['scales'][cid],config);oa.set_title(f"{method} {stage} {case['target_disease']} | score={info['sigmoid_score']:.3f}");one.savefig(out/'overlays'/f'{cid}_{stage}.png',dpi=220,bbox_inches='tight');plt.close(one)
    display_method={'er':'ER (disclosed adaptations)','derpp':'DER++ (disclosed adaptations)','lwf':'LwF','ewc':'EWC','mas':'MAS','vanilla':'Vanilla'}.get(method,method)
    fig.suptitle(f'{display_method} — {config.get('run_tier','pilot')} MD-MCIL\nA: patient-paired retention trajectories | B: fixed positive dev cases',fontsize=15)
    note='Positive Integrated Gradients; per-case T0 color scale frozen across stages/methods.' if passed else 'Attribution sanity check failed: main figure shows inputs and scores only; signed arrays retained for diagnosis.'
    fig.supxlabel(note+' CT always enters the model as a complete volume. Heatmaps are not lesion annotations.',fontsize=9)
    stem='motivation_'+method.lower().replace('+','p').replace(' ','_');fig.savefig(out/(stem+'.pdf'),dpi=300);fig.savefig(out/(stem+'.png'),dpi=300);plt.close(fig)

def main(args):
    out=args.output_directory;start=time.monotonic();spec=ProtocolSpec.from_json(args.protocol_manifest);config=json.loads(args.attribution_config.read_text());config['run_tier']=args.run_tier;manifest=json.loads(args.case_manifest.read_text());mapping=json.loads(args.checkpoint_stage_mapping.read_text())
    if args.run_tier=='formal':
        validate_formal_sources(args.prediction_directory.parent,args.run_id,args.method,spec,mapping,config,json.loads(args.data_config.read_text()),args.registry)
    out.mkdir(parents=True,exist_ok=False);args._output_created=True
    if args.registry:append_event(args.registry,{'run_id':args.run_id,'method':args.method,'event_type':'visualization_start','visualization':str(out),'status':'RUNNING'})
    assert digest(args.case_manifest)==config['case_manifest_sha256'];assert all(pathlib.Path(mapping[t]).is_file() for t in spec.stage_names)
    torch.set_num_threads(1);torch.set_num_interop_threads(1);device=torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    atomic_json(out/'status.json',{'status':'RUNNING','utc':utc(),'run_id':args.run_id,'method':args.method})
    population,cohorts=metrics(args.prediction_directory,spec,config['bootstrap_replicates'],config['bootstrap_seed'],config['low_support_threshold']);population.to_parquet(out/'motivation_population_metrics.parquet',index=False);population.to_csv(out/'motivation_population_metrics.csv',index=False)
    inputs,arrays,details,calibration,report=attribution_cases(manifest,config,mapping,spec,out,device)
    render(population,manifest,inputs,arrays,details,calibration,report,config,spec,out,args.method)
    resolved={'utc':utc(),'run_id':args.run_id,'method':args.method,'formal':args.run_tier=='formal','run_tier':args.run_tier,'arguments':{k:str(v) for k,v in vars(args).items()},'attribution_config':config,'cohorts':cohorts,'checkpoint_sha256':{t:digest(p) for t,p in mapping.items()},'prediction_sha256':{t:digest(args.prediction_directory/f'test_{t}.parquet') for t in spec.stage_names},'protocol_file_sha256':digest(args.protocol_manifest),'protocol_semantic_sha256':spec.protocol_sha256,'case_manifest_sha256':digest(args.case_manifest),'code_commit':subprocess.check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'attribution_sanity_passed':report['passed'],'wall_seconds':time.monotonic()-start,'AP_plot_limits_pp':[-100,100]}
    atomic_json(out/'resolved_visualization_config.json',resolved);shutil.copy2(args.case_manifest,out/'motivation_cases.json');shutil.copy2(args.attribution_config,out/'motivation_attribution_config.json');atomic_json(out/'attribution_scale.json',calibration)
    (out/'README.md').write_text('# MD-MCIL motivation figure\n\nInputs: immutable per-stage predictions, protocol and four hash-selected positive dev cases. AP curves use the same source-specific test subjects at every stage and 1000 paired patient bootstrap draws. Undefined metrics remain N/A; class support and valid bootstrap counts are in the plotting table.\n\nPanel A uses fixed -100..100 percentage-point axes across all methods. Panel B uses pre-sigmoid class-logit Integrated Gradients; CT forward and gradients retain full depth. The zero baseline is in model units: mid-grey CXR and 0 HU CT. Positive evidence overlays use a T0 Vanilla-derived fixed scale for each case; signed raw arrays are retained. Heatmaps are withheld if the target-replacement/occlusion or numerical completeness check fails (numerical rejection added after the initial T0 diagnostic; see suite VIS-001). Attribution is not lesion ground truth.\n\nAll CLI arguments, hashes and checkpoint mappings are in resolved_visualization_config.json. Reproduce using scripts/codex_visualize.py and those paths. ER/DER++ retain the existing disclosed replay adaptations.\n\nReferences: [Integrated Gradients](https://proceedings.mlr.press/v70/sundararajan17a.html); the user-requested fixed-case/cross-stage and per-domain comparison layout is documented in the suite handoff.\n')
    atomic_json(out/'status.json',{'status':'COMPLETE','utc':utc(),'run_id':args.run_id,'attribution_sanity_passed':report['passed'],'wall_seconds':time.monotonic()-start});print(json.dumps(resolved),flush=True)
    if args.registry:append_event(args.registry,{'run_id':args.run_id,'method':args.method,'event_type':'visualization_complete','visualization':str(out),'status':'COMPLETED','attribution_sanity_passed':report['passed'],'calibration_sha256':digest(config['calibration_file']),'wall_seconds':time.monotonic()-start})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run-tier',choices=['pilot','qualification','formal'],default='pilot');p.add_argument('--registry',type=pathlib.Path)
    for name in ['run-id','method','protocol-manifest','checkpoint-stage-mapping','prediction-directory','case-manifest','attribution-config','output-directory','data-config']:
        p.add_argument('--'+name,required=True,type=str if name in ['run-id','method'] else pathlib.Path)
    args=p.parse_args()
    try:main(args)
    except Exception as error:
        if getattr(args,"_output_created",False):
            atomic_json(args.output_directory/'status.json',{'status':'FAILED','utc':utc(),'error':str(error),'run_id':args.run_id})
            if args.registry:append_event(args.registry,{'run_id':args.run_id,'event_type':'visualization_failed','status':'FAILED','visualization':str(args.output_directory),'error':str(error)})
        raise
