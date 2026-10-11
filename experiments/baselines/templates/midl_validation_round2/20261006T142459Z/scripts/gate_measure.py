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

