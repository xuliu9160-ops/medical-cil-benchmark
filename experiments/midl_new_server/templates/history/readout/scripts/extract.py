from common import *
import fcntl,traceback,pandas as pd
from torch.utils.data import Dataset,DataLoader
from remcil.data.manifest_dataset import ManifestRow
from remcil.evaluation.artifacts import anonymous_id
class Inputs(Dataset):
 def __init__(self,rows,loader):self.rows=rows;self.loader=loader
 def __len__(self):return len(self.rows)
 def __getitem__(self,i):
  r=self.rows[i];row=ManifestRow(**r['row'],observations={},supervision_bits='0'*18,stage_id=r['first_stage'])
  return r['index'],self.loader(pathlib.Path(r['root']),row)
def main(arm):
 runtime();out=R/f'outputs/features/{arm}';out.mkdir(parents=True,exist_ok=True)
 lock=open(out/'worker.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 if (out/'complete.json').exists():return
 assert torch.cuda.is_available() and torch.cuda.device_count()==1
 f=read(R/'freeze.json');assert sha(R/'freeze.json')==read(R/'freeze.sha256.json')['sha256']
 idx=read(R/'outputs/input_index.json');assert sha(R/'outputs/input_index.json')==f['feature']['input_index_sha256']
 key=digest([f['checkpoints'][arm]['encoder_sha256'],f['feature']]);model=load_model(arm).cuda();_,prov=provider()
 before=model_state_sha256(model.state_dict());start=time.monotonic();batches=0;processed=0;reuse=0;checks=read(out/'direct_head_checks.json') if (out/'direct_head_checks.json').exists() else [];ledger=[]
 torch.cuda.reset_peak_memory_stats();identity=dict(arm=arm,uuid=os.environ['CUDA_VISIBLE_DEVICES'],gpu=torch.cuda.get_device_name(0),visible='cuda:0',key=key,freeze_sha256=sha(R/'freeze.json'))
 write(out/'identity.json',identity)
 for stage in STAGES:
  for split in ['train','dev']:
   for source in SOURCES:
    rows=[r for r in idx if r['first_stage']==stage and r['first_split']==split and r['source']==source]
    bs=32 if source==SOURCES[0] and split=='train' else 8
    group=stage+'_'+source+'_'+split;todo=[]
    for offset in range(0,len(rows),bs):
     chunk=rows[offset:offset+bs];path=out/f'chunks/{group}_{offset:06d}.npz';mark=path.with_suffix('.json')
     if mark.exists():
      c=read(mark);assert c['key']==key and sha(path)==c['sha256'];reuse+=len(chunk);ledger.append(c);continue
     todo.extend(chunk)
    # A done marker is written for every full deterministic batch. Only unfinished batches are read.
    dl=DataLoader(Inputs(todo,prov.loaders[source]),batch_size=bs,shuffle=False,num_workers=4,pin_memory=True)
    stage_start=time.monotonic()
    for ids,x in dl:
     chunk_start=next(k for k,r in enumerate(rows) if r['index']==int(ids[0]))
     path=out/f'chunks/{group}_{chunk_start:06d}.npz'
     assert torch.isfinite(x).all();x=x.cuda(non_blocking=True)
     with torch.inference_mode():
      h=model.forward_features(x);assert h.shape==(len(ids),768) and bool(torch.isfinite(h).all())
      if stage=='T0' and split=='dev' and not any(c['source']==source for c in checks):
       direct=model(x);cached=model.head(h);err=(direct-cached).abs();passed=torch.allclose(direct,cached,atol=1e-5,rtol=1e-4)
       checks.append(dict(source=source,indices=ids.tolist(),max_abs=float(err.max()),mean_abs=float(err.mean()),passed=passed));assert passed;write(out/'direct_head_checks.json',checks)
     features=h.cpu().numpy();npwrite(path,idx=ids.numpy(),features=features)
     c=dict(key=key,path=str(path.relative_to(R)),sha256=sha(path),count=len(ids),group=group);write(path.with_suffix('.json'),c);ledger.append(c)
     processed+=len(ids);batches+=1
     if batches%100==0:
      elapsed=time.monotonic()-start;rate=processed/elapsed;status=dict(status='EXTRACTING',utc=utc(),**identity,new_samples=processed,reused_samples=reuse,total=len(idx),batches=batches,wall_seconds=elapsed,inputs_per_second=rate,eta_seconds=(len(idx)-processed-reuse)/rate,peak_allocated_bytes=torch.cuda.max_memory_allocated())
      write(out/'status.json',status);print(json.dumps(status),flush=True)
    write(out/f'group_{group}.json',dict(seconds=time.monotonic()-stage_start,new_inputs=len(todo),all_inputs=len(rows),batch_size=bs))
 assert processed+reuse==len(idx)
 matrix=np.lib.format.open_memmap(out/'features.partial.npy',mode='w+',dtype=np.float32,shape=(len(idx),768));seen=np.zeros(len(idx),dtype=bool)
 for c in ledger:
  chunk=np.load(R/c['path']);ids=chunk['idx'];assert not seen[ids].any();matrix[ids]=chunk['features'];seen[ids]=True
 assert seen.all() and np.isfinite(matrix).all();matrix.flush();del matrix
 (out/'features.partial.npy').replace(out/'features.npy')
 assert model_state_sha256(model.state_dict())==before
 write(out/'direct_head_checks.json',checks)
 # Original T0 dev: cached features -> native head, same batch8 as historical evaluation.
 X=np.load(out/'features.npy',mmap_mode='r');scores={};native=[]
 old=pd.read_parquet(P/f'outputs/t0/{arm}/dev_predictions.parquet')
 for source in SOURCES:
  lab=dev_labels('T0',source);parts=[]
  with torch.inference_mode():
   for offset in range(0,len(lab['idx']),8):parts.append(model.head(torch.from_numpy(X[lab['idx'][offset:offset+8]].copy()).cuda()).cpu().numpy())
  scores[source]=np.concatenate(parts);ident=read(R/f'outputs/identities/T0_{source}_dev.json');oldsub=old[old.source==source].set_index('sample_id');oldvalues=np.stack([oldsub.loc[anonymous_id(source,r['sample']),'logits'] for r in ident])
  assert np.array_equal(np.stack([oldsub.loc[anonymous_id(source,r['sample']),'valid_masks'] for r in ident]),lab['mask'][:,:6])
  delta=np.abs(scores[source]-oldvalues);passed=np.allclose(scores[source],oldvalues,atol=1e-5,rtol=1e-4)
  native.append(dict(source=source,count=len(ident),max_abs=float(delta.max()),mean_abs=float(delta.mean()),allclose=bool(passed)));assert passed,(source,float(delta.max()))
 metrics=report_metrics(scores,'T0');historic=read(P/f'outputs/t0/{arm}/dev_metrics.json');diff={k:metrics['macro'][k]-historic[k+'_source_then_disease_macro'] for k in ['AP','AUROC']}
 assert max(abs(x) for x in diff.values())<=1e-6,diff
 write(out/'native_head_check.json',dict(passed=True,direct_checks=checks,full_prediction_checks=native,metric_differences=diff,metrics=metrics))
 elapsed=time.monotonic()-start;write(out/'complete.json',dict(status='COMPLETE',utc=utc(),**identity,sha256=sha(out/'features.npy'),rows=len(idx),shape=[len(idx),768],dtype='float32',new_inputs=processed,reused_inputs=reuse,seconds_this_process=elapsed,peak_allocated_bytes=torch.cuda.max_memory_allocated(),peak_reserved_bytes=torch.cuda.max_memory_reserved(),max_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,feature_bytes=(out/'features.npy').stat().st_size,chunk_bytes=sum((R/c['path']).stat().st_size for c in ledger),encoder_unchanged=True))
 write(out/'status.json',read(out/'complete.json'));print('EXTRACTION_COMPLETE',arm,elapsed,flush=True)
if __name__=='__main__':
 try:main(sys.argv[1])
 except BaseException as e:
  write(R/f'outputs/features/{sys.argv[1]}/failure_{int(time.time())}.json',dict(utc=utc(),error=repr(e),traceback=traceback.format_exc()));raise
