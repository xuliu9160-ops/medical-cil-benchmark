from pathlib import Path
import hashlib,json,os
ROOT=Path('@WORKSPACE@/MD-MCIL')
NAME='shared5_three_stage_s2027_20260919_r1'
SUITE=ROOT/'independent_runs'/NAME
CODE=ROOT/'code'/NAME
COORD=ROOT/'independent_runs/coordination_20260919'
CLASSES=['Lung Opacity','Cardiomegaly','Atelectasis','Pleural Effusion','Consolidation']
IDS=[0,1,6,7,12]
INTRO=[0,0,1,1,2]
SOURCES=['native_2d','native_3d']
DEPS=['closed_mas_mechanism_20260919','closed_new_baselines_20260919','closed_unified_vs_separate_20260919']
def read(p):return json.loads(Path(p).read_text())
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.partial')
 with tmp.open('w') as f:json.dump(d,f,indent=2,ensure_ascii=False,allow_nan=False);f.flush();os.fsync(f.fileno())
 os.replace(tmp,p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def reference(method):
 return ROOT/'experiments/formal'/('formal_joint_three_stage_s2027_20260913_r1' if method=='joint' else 'formal_v011_s2027_20260909_r3_'+method)
def runroot(method):return SUITE/'runs'/('shared5_'+method+'_s2027_r1')
def method_config(method):return read(CODE/'configs/methods'/f'{method}.json')
