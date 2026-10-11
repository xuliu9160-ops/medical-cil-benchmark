"""Freeze admission inputs, generate and atomically register one bounded queue batch."""
import argparse,json,hashlib,subprocess,fcntl,os,datetime,sys
from pathlib import Path
from remcil.training.runner import RunPlan
from remcil.methods.mas_compact import CompactMAS
from remcil.training.provenance import run_identity,validate_freeze

def dump(p,d):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.partial');tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');os.replace(tmp,p)
def main():
    p=argparse.ArgumentParser();p.add_argument('--study',type=Path,required=True);p.add_argument('--snapshot',type=Path,required=True);p.add_argument('--submit',action='store_true');a=p.parse_args();study=a.study.resolve();code=a.snapshot.resolve();root=study.parents[1];coord=root/'independent_runs/coordination_20260919';commit=subprocess.check_output(['git','-C',str(code),'rev-parse','HEAD'],text=True).strip();assert not subprocess.check_output(['git','-C',str(code),'status','--porcelain'],text=True)
    import xml.etree.ElementTree as ET
    test=ET.parse(study/'evidence/cpu_tests.xml').getroot();assert all(int(x.attrib.get('failures',0))==0 and int(x.attrib.get('errors',0))==0 for x in test.iter('testsuite'))
    assert json.loads((study/'evidence/cpu_manifest_check.json').read_text())['status']=='COMPLETED'
    assert json.loads((study/'analysis/historical/evaluation_status.json').read_text())['status']=='COMPLETED'
    suite=json.loads((study/'suite.json').read_text());old=json.loads((root/'independent_runs/mas_mechanism_20260919/configs/M0_freeze.json').read_text())
    frozen=[study/'study_plan.md',study/'suite.json',study/'initialization/source_hashes.json',study/'evidence/cpu_tests.xml',study/'evidence/cpu_manifest_check.json']
    for v in suite['variants']:
        plan=RunPlan.from_json(study/'configs'/f'{v}.json');m=CompactMAS(v);gpu=1 if v.startswith('S-') else 0
        f={'readiness':'GO','git_commit':commit,'protocol_sha256':plan.spec.protocol_sha256,'common_config_sha256':plan.config.config_sha256,'method_hyperparameters':{m.name:m.describe()['hyperparameters']},'data_config':plan.data,'budget_approval':{'source':'user 2026-09-22 round2 and explicit advancement before stalled shared5 gate','core_sequences_reusing_T0':4,'single_stage_continuations':3,'calibration_registered':0},'execution':{**old['execution'],'allowed_cuda_visible_devices':[str(gpu)]},'manifest_sha256':old['manifest_sha256'],'initialization':suite['T0_complete'] if gpu==0 else suite['M0_T2_complete'],'checkpoint_selection':'last_epoch','qualification':'CPU passed; registered GPU preflight must COMPLETE before formal dependency can launch'}
        path=study/'configs'/f'{v}_freeze.json';dump(path,f);frozen += [study/'configs'/f'{v}.json',path]
    # Bind actual protocol, manifests, budgets and prior adoption plan, not just their names.
    frozen += [root/'data/benchmark_v0.2.0'/name for name in ['protocol.json','training_budget.json','input_file_inventory.csv']]
    frozen += list((root/'data/benchmark_v0.2.0/manifests').glob('*.parquet'))
    frozen += [root/'independent_runs/mas_mechanism_20260919/configs/M0_plan.json']
    release={'commit':commit,'base_commit':'43ea797880629d4c7cbdb771b49fc4155adfea53','snapshot':str(code),'files':{str(x):hashlib.sha256(x.read_bytes()).hexdigest() for x in frozen},'created_utc':datetime.datetime.now(datetime.timezone.utc).isoformat()};dump(study/'code_release.json',release)
    py=str(root/'environment/venv/bin/python');prefix='mas2_20260922';jobs=[];env={'PYTHONPATH':str(code/'src')+':'+str(code/'scripts/mas_round2'),'PYTHONDONTWRITEBYTECODE':'1'}
    def job(name,script,args,gpu,deps,completion,full=False):
        row={'id':prefix+'_'+name,'batch':'mas_compact_source_round2','command':[py,'-u','-B',str(code/'scripts/mas_round2'/script),'--study',str(study),*args],'cwd':str(code),'env':env,'allowed_gpus':[gpu] if gpu is not None else [0,1],'dependencies':deps,'priority':2000,'completion_file':str(completion),'completion_status':'COMPLETED','full_sequence':full,'code_release':str(study/'code_release.json'),'queue_policy':'user-authorized advancement before stalled shared5; no gate mutation'};jobs.append(row);return row['id']
    prerequisite=['uvs_final_report_20260919_r1'];p0=job('preflight0','preflight.py',['--gpu','0'],0,prerequisite,study/'evidence/preflight_gpu0.json');p1=job('preflight1','preflight.py',['--gpu','1'],1,prerequisite,study/'evidence/preflight_gpu1.json')
    core=p0
    for v in ['C0','C1','C2','C3']:core=job(v.lower(),'run.py',['--variant',v],0,[core],study/'runs'/v/'verification.json',True)
    source=job('source_boundary','source_boundary.py',[],1,[p1],study/'evidence/source_boundary.json')
    for v in ['S-CXR','S-CT','S-Both']:source=job(v.lower().replace('-','_'),'run.py',['--variant',v],1,[source],study/'runs'/v/'verification.json')
    job('report','report.py',[],None,[core,source],study/'analysis/completion.json')
    dump(study/'queue/jobs.json',jobs)
    for row in jobs:dump(study/'queue'/(row['id']+'.json'),row)
    state=json.loads((coord/'state.json').read_text());assert state['jobs'][prerequisite[0]]['status']=='COMPLETED'
    # Validate all formal identities without initializing a GPU.
    for v in suite['variants']:
        plan=RunPlan.from_json(study/'configs'/f'{v}.json');identity=run_identity(plan.spec,plan.config,CompactMAS(v),plan.data);os.environ['CUDA_VISIBLE_DEVICES']='1' if v.startswith('S-') else '0';validate_freeze(plan.config.release_freeze,identity)
    dump(study/'evidence/admission_validation.json',{'status':'COMPLETED','commit':commit,'variants':suite['variants'],'GPU_allocation':'none; CPU identity validation only'})
    if a.submit:
        with (coord/'registry.lock').open('a+') as handle:
            fcntl.flock(handle,fcntl.LOCK_EX)
            for row in jobs:
                path=coord/'jobs'/(row['id']+'.json')
                if path.exists() and json.loads(path.read_text())!=row:raise ValueError('immutable queue ID exists '+row['id'])
            for row in jobs:
                path=coord/'jobs'/(row['id']+'.json')
                if not path.exists():dump(path,row)
        dump(study/'queue/submission.json',{'status':'REGISTERED','utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'ids':[j['id'] for j in jobs],'scheduler':str(coord/'scheduler.py'),'new_scheduler_started':False,'priority_override_authorized':True,'monitoring_after_submission':False})
    print(json.dumps({'submitted':a.submit,'jobs':[(x['id'],x['allowed_gpus'],x['dependencies']) for x in jobs]},indent=2))
if __name__=='__main__':main()
