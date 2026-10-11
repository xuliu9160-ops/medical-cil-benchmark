from common import *
import torch,gc
cat=read(R/'asset_catalog.json');records=[]
for a in cat['assets']:
 for stage in a['stages']:
  for item in stage['checkpoints']:
   if not item['exists']:continue
   path=Path(item['path']);before=path.stat();d=torch.load(path,map_location='cpu',weights_only=False,mmap=True);after=path.stat();assert (before.st_size,before.st_mtime_ns)==(after.st_size,after.st_mtime_ns);ref=d.get('method_state_ref');item.update(model_tensor_sha256=d.get('model_state_sha256'),method_state_semantic_sha256=d.get('method_state_sha256'),method_runtime_state_sha256=d.get('method_runtime_state_sha256'),external_method_state=(dict(ref,path=str(path.parent/ref['path'])) if ref else None),checkpoint_kind=d.get('kind'),consolidation_complete=d.get('consolidation_complete'),global_step=d.get('global_step'),protocol_sha256=d.get('protocol_sha256'),read_utc=utc(),stable_header_read=True,fingerprint_status='checkpoint header fingerprint; B evaluation validates actual model tensors on load; no full file rehash')
   if ref:assert (path.parent/ref['path']).exists()
   del d;gc.collect()
 print('header inventory',a['key'],a['seed'],flush=True)
write(R/'asset_catalog_with_state.json',cat)
