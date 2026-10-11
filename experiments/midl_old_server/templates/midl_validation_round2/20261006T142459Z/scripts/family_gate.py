from gate_measure import *
def main(fam):
 jobs=[j for j in read(R/'configs/c_matrix.json') if j['method']==fam];assert all((R/'runs'/j['name']/'verification.json').exists() for j in jobs)
 V=P.parent/'midl_validation/20261005T012001Z';old=[j for j in read(V/'configs/c_matrix.json') if j['method']==fam];assets=read(R/'asset_catalog.json')['assets'];decisions=[];allinputs=[];allrows=[]
 for seed in [2027,2028,2029]:
  ref=next(a for a in assets if a['key']==fam and a['seed']==seed);js=old if seed==2027 else [j for j in jobs if j['seed']==seed];points=[]
  candidates=[('reference',Path(ref['run_root']),{'ewc':10000,'si':1000,'lwf':1}[fam])]+[(label,(V if seed==2027 else R)/'runs'/next(j['name'] for j in js if f'_{label}_' in j['name']),next(j['strength'] for j in js if f'_{label}_' in j['name'])) for label in ['low','high']]
  for label,root,strength in candidates:
   p,rows,inputs=measure(root,label,fam,strength);p['seed']=seed;points.append(p);allinputs.extend(inputs);allrows.extend({**r,'seed':seed} for r in rows)
  if any(p['status']!='VALID' for p in points):decisions.append({'seed':seed,'status':'INDETERMINATE','points':points});continue
  bestmap=next(p for p in points if abs(p['T3_dev_mAP']-max(q['T3_dev_mAP'] for q in points))<=1e-12);bestfws=next(p for p in points if abs(p['Fws']-min(q['Fws'] for q in points))<=1e-12);diff=bestmap['Fws']-bestfws['Fws'];d={'seed':seed,'status':'PASS' if diff>=.03 else 'FAIL','best_map':bestmap['point'],'best_fws':bestfws['point'],'signal_difference':diff,'points':points}
  if seed==2027:
   prior=next(q for q in read(V/'development_gate.json')['families'] if q['family']==fam);assert prior['status']==d['status'] and abs(prior['signal_difference']-diff)<1e-12
  decisions.append(d)
 write(R/'outputs'/f'gate_{fam}_inputs.json',allinputs);write(R/'outputs'/f'gate_{fam}.json',{'family':fam,'sealed_utc':utc(),'seeds':decisions,'input_manifest_sha256':sha(R/'outputs'/f'gate_{fam}_inputs.json'),'training_freeze_sha256':sha(R/'training_freeze.json'),'tie_rule':'reference-low-high independent of selection tie rule','historical_tests_visible':True,'no_mean_gate':True,'meaning':'finite grid dev disagreement, not significance or training acceptance','new_test_entry_allowed':True});pd.DataFrame(allrows).to_csv(R/'outputs'/f'gate_{fam}_metrics.csv',index=False)
if __name__=='__main__':main(sys.argv[1])
