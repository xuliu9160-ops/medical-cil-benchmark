from analysis_core import *
import subprocess
assets=catalog(True);rows=[];selections=[];complete=[]
for fam in ['ewc','si','lwf']:
 gate=R/'outputs'/f'gate_{fam}.json';js=[j for j in read(R/'configs/c_matrix.json') if j['method']==fam]
 if not gate.exists() or not all((R/'runs'/j['name']/'test_verification.json').exists() for j in js):continue
 complete.append(fam);part=[]
 for a in assets:
  if a['key'] not in [fam,fam+'_low',fam+'_high']:continue
  for split in ['dev','test']:q,_=point(a,split);part.append(q)
 assert len(part)==18
 sel=selection([r for r in part if r['split']=='dev'],3);write(R/'outputs'/f'family_{fam}_point_selection.json',{'family':fam,'utc':utc(),'rows':part,'selection':sel,'independent_of_other_family_status':True});rows.extend({**q,'family':fam} for q in part);selections.extend({**q,'family':fam} for q in evaluate_selections(sel,part))
if rows:
 pd.DataFrame(rows).to_csv(R/'outputs/completed_family_points.csv',index=False);pd.DataFrame(selections).to_csv(R/'outputs/completed_family_selections.csv',index=False)
 latest=R/'outputs'/('pool20_paired_CI.csv' if (R/'outputs/pool20_paired_CI.csv').exists() else 'pool14_paired_CI.csv');scopes=set(pd.read_csv(latest).scope) if latest.exists() else set()
 if any('family_'+fam not in scopes for fam in complete):subprocess.run([sys.executable,'-B',str(R/'scripts/paired_pairs.py'),'14'],check=True)
