from c_gate import *
from bootstrap_a import weighted,ci

def main():
 guard_writes();assert read(R/'outputs/C_test_status.json')['status']=='COMPLETE';jobs=read(R/'configs/c_matrix.json');metricsrows=[];points=[];inputs=[];intervals=[];cost=[]
 for family,rs in [('ewc',10000),('si',1000),('lwf',1)]:
  js=[j for j in jobs if j['method']==family];roots=[('reference',Path(js[0]['reference']),rs)]+[('low' if 'low' in j['name'] else 'high',R/'runs'/j['name'],j['strength']) for j in js];boot={}
  for label,root,strength in roots:
   summary,rows,files=measure(root,label,family,strength,split='test');points.append(summary);metricsrows.extend(rows);inputs.extend(files);units={};draws={}
   for stage in ['T0','T2','T3']:
    path=root/'predictions'/f'test_{stage}.parquet';ss=path.stat();units[stage]=load_prediction({'path':str(path),'bytes':ss.st_size,'mtime_ns':ss.st_mtime_ns,'stable':True,'exists':True});df=pd.read_parquet(path)
    for source,g in df.groupby('source'):
     pop=np.unique(g.patient_id.astype(str));seed=int.from_bytes(hashlib.sha256(f'314159:2027:{source}'.encode()).digest()[:8],'little');weights=np.random.default_rng(seed).multinomial(len(pop),np.full(len(pop),1/len(pop)),size=1000).astype(float);draws[source]=(pop,weights)
   losses=[];b={}
   for c in [1,10]:
    for source in ['native_2d','native_3d']:
     u=units[TAU[c]][source,c];v=units['T3'][source,c];pop,w=draws[source];f0=weighted(u,w,pop);f3=weighted(v,w,pop);loss=f0[:,1]-f3[:,1];b[source,c]={'loss':loss,'u':u,'v':v};losses.append(loss);intervals.append({'family':family,'point':label,'source':source,'class_name':CLASSES[c],'metric':'signed_AUROC_loss',**ci(loss)})
   b['fws']=np.max(losses,axis=0);intervals.append({'family':family,'point':label,'source':'independent_CXR_CT','class_name':'four cells','metric':'Fws',**ci(b['fws'])});boot[label]=b
  for label in ['low','high']:
   for c in [1,10]:
    for source in ['native_2d','native_3d']:
     a=boot[label][source,c];b=boot['reference'][source,c];assert np.array_equal(a['u']['ids'],b['u']['ids']) and np.array_equal(a['u']['y'],b['u']['y']);intervals.append({'family':family,'point':label,'reference':'reference','source':source,'class_name':CLASSES[c],'metric':'retention_change_difference',**ci(b['loss']-a['loss'])})
   intervals.append({'family':family,'point':label,'reference':'reference','source':'independent_CXR_CT','class_name':'four cells','metric':'Fws_difference',**ci(boot[label]['fws']-boot['reference']['fws'])})
 for j in jobs:
  root=R/'runs'/j['name'];manifest=read(root/'run_manifest.json');diag=root/'diagnostics/events.jsonl';events=[json.loads(x) for x in diag.read_text().splitlines()] if diag.exists() else []
  for stage in manifest['stages']:
   epochs=stage.get('epochs_detail',[]);cost.append({'run_id':j['name'],'family':j['method'],'strength':j['strength'],'stage':stage['stage'],'inherited_updates':9050 if stage['stage']=='T0' else 0,'new_updates':0 if stage['stage']=='T0' else stage['optimizer_steps'],'importance_seconds':sum(x.get('importance_seconds',0) for x in events if x.get('stage')==stage['stage'] and x.get('event')=='consolidation'),'GPU_UUID':UUID if 'UUID' in globals() else '@GPU1_UUID@','dev_test_cost_separate':True})
 write(R/'outputs/C_test_points.json',points);write(R/'outputs/C_test_inputs.json',inputs);pd.DataFrame(metricsrows).to_csv(R/'outputs/C_test_metrics.csv',index=False);pd.DataFrame(intervals).to_csv(R/'outputs/C_test_bootstrap.csv',index=False);pd.DataFrame(cost).to_csv(R/'outputs/C_cost.csv',index=False)
 assert sum(x['new_updates'] for x in cost)==108720;write(R/'outputs/C_completion.json',{'status':'COMPLETE','gate':read(R/'development_gate.json')['status'],'new_training_updates':108720,'new_sequences':6,'reference_trainings_added':0,'T0_retrained':False,'test_entry':read(R/'test_entry.json'),'scope':'seed2027 only; no additional strengths/seeds','utc':utc()});print('C complete')
if __name__=='__main__':main()
