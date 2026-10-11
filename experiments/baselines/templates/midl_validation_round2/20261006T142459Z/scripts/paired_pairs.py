from analysis_core import *
def main(pool):
 start=time.monotonic();assets=catalog(True);lookup={(a['seed'],a['key']):a for a in assets};selected=read(R/'outputs'/f'pool{pool}_selection_lock.json')['selections'];requests=[]
 for seed in [2027,2028,2029]:
  for low in ['mas_lambda_0p5','mas_lambda_0p25']:requests.append({'seed':seed,'a':low,'b':'mas','scope':'MAS_primary','metrics':['CM_CXR_delta']})
  a=next(q for q in selected if q['seed']==seed and q['criterion']=='constrained' and q['epsilon']==.02);b=next(q for q in selected if q['seed']==seed and q['criterion']=='max_mAP')
  if a['status']==b['status']=='SELECTED':requests.append({'seed':seed,'a':a['key'],'b':b['key'],'scope':f'pool{pool}_epsilon2','metrics':['Fws','mAP']})
  for fam in ['ewc','si','lwf']:
   gate=R/'outputs'/f'gate_{fam}.json'
   if gate.exists() and all((R/'runs'/j['name']/'test_verification.json').exists() for j in read(R/'configs/c_matrix.json') if j['method']==fam):
    d=next(q for q in read(gate)['seeds'] if q['seed']==seed)
    if d['status']!='INDETERMINATE':
     k=lambda pt:fam if pt=='reference' else fam+'_'+pt
     if (seed,k(d['best_map'])) in lookup and (seed,k(d['best_fws'])) in lookup:requests.append({'seed':seed,'a':k(d['best_map']),'b':k(d['best_fws']),'scope':f'family_{fam}','metrics':['Fws','mAP']})
 write(R/'outputs'/f'pool{pool}_pair_requests.json',{'utc':utc(),'requests':requests,'conditional_on':'fixed dev selections; no selection process uncertainty','RNG':271828,'repeats':10000})
 out=[]
 for seed in [2027,2028,2029]:
  req=[q for q in requests if q['seed']==seed];keys=sorted(set(k for q in req for k in [q['a'],q['b']]));pops=populations(lookup[seed,'mas'],'test');weights=bootweights(pops,seed,'test');cache={};points={}
  for key in keys:
   a=lookup[seed,key];p=R/'private'/f'paired_draws_{seed}_{key}.npz';meta=p.with_suffix('.json');expected={'population_definition':'full source patient cohort including all-unknown-label records v2','population_sha256':{s:hashlib.sha256('\n'.join(pop).encode()).hexdigest() for s,pop in pops.items()},'population_counts':{s:len(pop) for s,pop in pops.items()},'prediction_sha256':{st:sha(info(a,st,'test')['path']) for st in ['T0','T1','T2','T3']},'RNG':271828,'repeats':10000,'AP_validity':'requires both positive and negative in every legal source/class; no source drop'};needfull=any(key in [q['a'],q['b']] and 'mAP' in q['metrics'] for q in req)
   if p.exists():
    assert meta.exists() and read(meta)==expected, 'draw cache inputs changed'
    with np.load(p) as z:draws={k:z[k] for k in z.files}
   else:draws={}
   if 'CM_CXR_delta' not in draws or needfull and 'mAP' not in draws:
    apops=populations(a,'test');assert all(np.array_equal(pops[s],apops[s]) for s in SOURCES);draws=score_draws(a,'test',pops,weights,needfull);np.savez_compressed(p,**draws);write(meta,expected)
   cache[key]=draws;row,_=point(a,'test');points[key]={'mAP':row['mAP'],'Fws':row['Fws'],'CM_CXR_delta':-row['loss_c1_native_2d']}
  for q in req:
   for metric in q['metrics']:
    aa=lookup[seed,q['a']];bb=lookup[seed,q['b']]
    for st in ['T0','T2','T3']:
     for cell in CELLS:
      if cell[1]==10 and st=='T0':continue
      paired(units(aa,st,'test')[cell],units(bb,st,'test')[cell])
    diff=cache[q['a']][metric]-cache[q['b']][metric];out.append({**{k:v for k,v in q.items() if k!='metrics'},'metric':metric,'estimate':points[q['a']][metric]-points[q['b']][metric],**ci(diff),'orientation':'a minus b','conditional_on_fixed_dev_selection':True})
 pd.DataFrame(out).drop_duplicates(['seed','a','b','metric','scope']).to_csv(R/'outputs'/f'pool{pool}_paired_CI.csv',index=False);write(R/'outputs'/f'pairs{pool}_completion.json',{'status':'COMPLETE','rows':len(out),'repeats':10000,'seconds':time.monotonic()-start,'utc':utc(),'draw_cache_shared_across_pools':True})
 print('paired complete',pool,len(out),flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
