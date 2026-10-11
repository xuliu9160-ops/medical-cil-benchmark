from evaluate_a import *

def measure(root,label,family,strength,split="dev"):
 inputs=[];rows=[];allm={};allunits={}
 for stage in ['T0','T1','T2','T3']:
  path=root/'predictions'/f'{split}_{stage}.parquet';assert path.exists(),str(path);before=path.stat();h=sha(path);info={'path':str(path),'exists':True,'stable':True,'bytes':before.st_size,'mtime_ns':before.st_mtime_ns};units=load_prediction(info);assert (before.st_size,before.st_mtime_ns)==(path.stat().st_size,path.stat().st_mtime_ns);inputs.append({**info,'sha256':h});mm={}
  for (source,c),u in units.items():
   m=metrics(u['y'],u['z']);rows.append({'family':family,'point':label,'strength':strength,'stage':stage,'source':source,'class_id':c,'class_name':CLASSES[c],**m})
   if m['AP'] is not None:mm.setdefault(c,[]).append(m['AP'])
  allm[stage]={c:float(np.mean(v)) for c,v in mm.items()};allunits[stage]=units
 cells=[]
 for c in [1,10]:
  for source in ['native_2d','native_3d']:
   u=allunits[TAU[c]][source,c];v=allunits['T3'][source,c];assert np.array_equal(u['ids'],v['ids']) and np.array_equal(u['y'],v['y']) and np.array_equal(u['patients'],v['patients']);first=metrics(u['y'],u['z']);last=metrics(v['y'],v['z']);loss=None if first['AUROC'] is None or last['AUROC'] is None else first['AUROC']-last['AUROC'];cells.append({'class_name':CLASSES[c],'source':source,'first_stage':TAU[c],'first_AP':first['AP'],'final_AP':last['AP'],'first_AUROC':first['AUROC'],'final_AUROC':last['AUROC'],'loss':loss,'positive':first['positive'],'negative':first['negative']})
 losses=[x['loss'] for x in cells];valid=None not in losses;fws=max(losses) if valid else None;fmean=float(np.mean(losses)) if valid else None;summary={'family':family,'point':label,'strength':strength,'T3_'+split+'_mAP':float(np.mean(list(allm['T3'].values()))),'Fws':fws,'Fmean':fmean,'Fws_cells':[{'class_name':c['class_name'],'source':c['source']} for c in cells if valid and abs(c['loss']-fws)<=1e-12],'cells':cells,'status':'VALID' if valid else 'INDETERMINATE'}
 assert 0<=summary['T3_'+split+'_mAP']<=1
 return summary,rows,inputs

def main():
 guard_writes();jobs=read(R/'configs/c_matrix.json');assert all((R/'runs'/j['name']/'verification.json').exists() for j in jobs),'six dev sequences not complete'
 gate={'unit':'[0,1]','threshold':.03,'threshold_display':'3 percentage points','tie_tolerance':1e-12,'tie_order':['reference','low','high'],'test_new_candidates_opened':False,'historical_reference_test_visible':True,'families':[],'created_utc':utc(),'gate_code_sha256':sha(__file__),'metric_code_sha256':sha(R/'scripts/evaluate_a.py')};allrows=[];allinputs=[];points=[]
 for fam,refstrength in [('ewc',10000),('si',1000),('lwf',1)]:
  js=[j for j in jobs if j['method']==fam];family=[]
  for label,root,strength in [('reference',Path(js[0]['reference']),refstrength)]+[(('low' if 'low' in j['name'] else 'high'),R/'runs'/j['name'],j['strength']) for j in js]:
   s,rows,inputs=measure(root,label,fam,strength);family.append(s);allrows.extend(rows);allinputs.extend(inputs);points.append({k:v for k,v in s.items() if k not in ['cells','Fws_cells']})
  if any(x['status']!='VALID' for x in family):decision={'family':fam,'status':'INDETERMINATE','points':family}
  else:
   maximum=max(x['T3_dev_mAP'] for x in family);minimum=min(x['Fws'] for x in family)
   bestmap=next(x for x in family if abs(x['T3_dev_mAP']-maximum)<=1e-12)
   bestfws=next(x for x in family if abs(x['Fws']-minimum)<=1e-12)
   diff=bestmap['Fws']-bestfws['Fws'];decision={'family':fam,'status':'PASS' if diff>=.03 else 'FAIL','best_map':bestmap['point'],'best_fws':bestfws['point'],'signal_difference':diff,'points':family}
  gate['families'].append(decision)
 states=[f['status'] for f in gate['families']];gate['status']='PASS' if 'PASS' in states and 'INDETERMINATE' not in states else ('SIGNAL_WITH_INCOMPLETE_COVERAGE' if 'PASS' in states else ('FAIL' if all(s=='FAIL' for s in states) else 'INDETERMINATE'))
 write(R/'development_gate_inputs.json',allinputs);gate['input_manifest_sha256']=sha(R/'development_gate_inputs.json');gate['training_freeze_sha256']=sha(R/'training_freeze.json');gate['meaning']='finite three-point development signal, not significance/frontier/clinical safety';write(R/'development_gate.json',gate);(R/'development_gate.sha256').write_text(sha(R/'development_gate.json')+'  development_gate.json\n');pd.DataFrame(allrows).to_csv(R/'outputs/C_dev_metrics.csv',index=False);pd.DataFrame(points).to_csv(R/'outputs/C_three_point_summary.csv',index=False);print('gate',gate['status'],flush=True)
if __name__=='__main__':main()
