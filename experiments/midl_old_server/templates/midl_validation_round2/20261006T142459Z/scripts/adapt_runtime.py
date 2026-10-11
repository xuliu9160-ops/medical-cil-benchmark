from pathlib import Path
R=Path(__file__).resolve().parents[1]
p=R/'scripts/common.py';s=p.read_text();s=s.replace("UUID='@GPU1_UUID@'", "UUID=os.environ.get('CUDA_VISIBLE_DEVICES',''); GPU_INDEX={'@GPU0_UUID@':0,'@GPU1_UUID@':1}.get(UUID)")
s=s.replace("p.with_suffix(p.suffix+'.partial')","p.with_suffix(p.suffix+f'.{os.getpid()}.partial')")
s=s[:s.index('def gpu_lease():')]+'''def gpu_lease():
 assert GPU_INDEX is not None, 'explicit assigned GPU UUID required'
 if os.environ.get('ROUND2_GPU_LOCK_FD'):
  f=os.fdopen(os.dup(int(os.environ['ROUND2_GPU_LOCK_FD'])),'r+')
 else:
  f=open(P/f'independent_runs/coordination_20260919/gpu{GPU_INDEX}.lock','r+')
 fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
 row=subprocess.check_output(['nvidia-smi','-i',UUID,'--query-gpu=index,uuid,name,memory.free','--format=csv,noheader,nounits'],text=True).strip()
 assert row.startswith(str(GPU_INDEX)+', '+UUID)
 assert float(row.rsplit(',',1)[1])>=13000, row
 write(R/'evidence'/f'device_lease_gpu{GPU_INDEX}.json',{'utc':utc(),'pid':os.getpid(),'physical_index':GPU_INDEX,'uuid':UUID,'logical_device':'cuda:0','inventory':row,'original_lock_open_mode':'r+; existing inode; no truncate/write','minimum_free_MiB':13000})
 return f
''';p.write_text(s)
p=R/'scripts/c_runtime.py';s=p.read_text();start=s.index("EXPECTED_MODEL=");end=s.index('def method(j):');s=s[:start]+s[end:]
s=s.replace('actual==EXPECTED_MODEL',"actual==self.job['expected_model_hash']")
s=s.replace("raw['method_state_sha256']==EXPECTED_STATE[self.method.name]","raw['method_state_sha256']==self.job['expected_static_state_hash']")
s=s.replace("self.method.load_state_dict(src.method_state);assert", "assert state_sha256(src.method_state)==self.job['expected_merged_state_hash'];self.method.load_state_dict(src.method_state);assert")
s=s.replace('user fixed six strength scan, 18120 updates each, no T0 training','user fixed twelve strength sequences, 18120 updates each, no T0 training')
s=s.replace("f\"{j['method']}_acceptance.json\"","f\"{j['method']}_s{j['seed']}_acceptance.json\"")
s=s.replace("assert (R/'training_freeze.json').exists();r=Runner(j);result=r.run()", "assert (R/'training_freeze.json').exists();assert UUID==j['gpu_uuid'];prepare(j);r=Runner(j);result=r.run()")
s=s.replace(";assert result.stages[0].optimizer_steps_this_process==0", ";assert result.stages[0].optimizer_steps_this_process==0")
p.write_text(s)
p=R/'scripts/c_acceptance.py';s=p.read_text();s=s.replace('def main(family):','def main(family,seed):')
s=s.replace("if x['method']==family)","if x['method']==family and x['seed']==seed)")
s=s.replace('==EXPECTED_MODEL',"==j['expected_model_hash']").replace('==EXPECTED_STATE[family]',"==j['expected_static_state_hash']")
a=s.index(" write(R/'evidence'/f'{family}_T0_audit.json'");b=s.index('\n del src;',a);s=s[:a]+s[b:]
s=s.replace("f'{family}_technical_step5.pt'","f'{family}_s{seed}_technical_step5.pt'")
s=s.replace("j['canonical_t0'],EXPECTED_MODEL,R/'tmp'/family","j['canonical_t0'],j['expected_model_hash'],R/'tmp'/f'{family}_s{seed}'")
s=s.replace("if family=='lwf':assert not any(p.requires_grad for p in m.teacher.model.parameters())", "if family=='lwf':\n   assert not any(p.requires_grad for p in m.teacher.model.parameters());assert teacher_initial==j['expected_model_hash'];assert m.teacher.head_num_classes==6")
s=s.replace("def grad_probe(model,current):grad_hash.append(model_state_sha256({n:p.grad for n,p in model.named_parameters() if p.grad is not None}))", "def grad_probe(model,current):\n   grads={n:p.grad for n,p in model.named_parameters() if p.grad is not None};assert grads and all(torch.isfinite(g).all() for g in grads.values());grad_hash.append(model_state_sha256(grads))")
s=s.replace("f'{family}_technical.json'","f'{family}_s{seed}_technical.json'")
a=s.index(' # Recompute fixed T3 reference dev');s=s[:a]+''' # V already validated reference inference and unchanged formal engine. New pilot covers seed/GPU/T0 paths.
 for other in read(R/'configs/c_matrix.json'):
  if other['method']==family and other['seed']==seed:
   m=method(other);src=load_checkpoint(other['t0'],r.spec,expected_kind='resume',expected_stage='T0');m.load_state_dict(src.method_state);assert effective(m)==other['strength'];del m,src;gc.collect();prepare(other)
 write(R/'evidence'/f'{family}_s{seed}_acceptance.json',{'status':'PASS','family':family,'seed':seed,'utc':utc(),'technical_updates':technical_updates,'formal_updates':0,'reference_dev_recomputed':False,'reference_evidence_reused':'V accepted evaluator and immutable M dev predictions','wall_seconds':time.monotonic()-start,'gpu_uuid':UUID,'test_accessed':False,'fresh_formal_T0_required':True});print(family,seed,'acceptance PASS',flush=True)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
''';p.write_text(s)
