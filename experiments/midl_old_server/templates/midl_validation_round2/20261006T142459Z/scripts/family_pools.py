from analysis_core import *
rows=read(R/'outputs/pool14_dev_points.json')+read(R/'outputs/pool14_test_points.json')
if (R/'outputs/pool20_dev_points.json').exists():rows=read(R/'outputs/pool20_dev_points.json')+read(R/'outputs/pool20_test_points.json')
allpoints=[];allsel=[]
for fam,keys in [('mas',['mas','mas_lambda_0p5','mas_lambda_0p25']),('ewc',['ewc','ewc_low','ewc_high']),('si',['si','si_low','si_high']),('lwf',['lwf','lwf_low','lwf_high'])]:
 q=[r for r in rows if r['key'] in keys]
 if len(q)!=18:continue
 dev=[r for r in q if r['split']=='dev'];selected=selection(dev,3);write(R/'outputs'/f'family_pool_{fam}_selection_lock.json',{'family':fam,'utc':utc(),'dev_points':dev,'selection_rule':'same epsilon/tie rules as main pools, independent of C gate ref-low-high','selections':selected,'historical_test_visible':True});allsel.extend({**r,'family':fam} for r in evaluate_selections(selected,q));allpoints.extend({**r,'family':fam} for r in q)
pd.DataFrame(allsel).to_csv(R/'outputs/family_pool_selections.csv',index=False);pd.DataFrame(allpoints).to_csv(R/'outputs/family_pool_points.csv',index=False)
