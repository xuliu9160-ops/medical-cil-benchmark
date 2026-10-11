from common import *
import numpy as np,pandas as pd
cpu()
from remcil.data.manifest_dataset import Volume3DLoader,rows_from_records
from remcil.protocol import ProtocolSpec
from remcil.training.checkpoint import load_checkpoint
spec=ProtocolSpec.from_dict(read(R/'private/protocol.json'));df=pd.read_parquet(PROJECT/'data/benchmark_v0.2.0/manifests/ctrate_t0_dev.parquet');chosen=read(R/'private/technical/regression.json')['ctrate'];rows=rows_from_records(df[df.reconstruction_id.isin([x['reconstruction_id'] for x in chosen])].to_dict('records'),spec.global_classes)
loader=Volume3DLoader(cache_root=pathlib.Path('@CACHE_ROOT@/releases/benchmark_v0.1.1'));results=[]
for row in rows:
 x=loader(PROJECT/'source_data/ctrate_media',row);a=np.load(loader.cache_root/row.processed_path,allow_pickle=False);assert np.array_equal(x.numpy(),a.astype(np.float32)[None]);results.append({'shape':list(x.shape),'dtype':str(x.dtype),'exact':True})
slots=read(R/'private/model_slots.catalog.json');s=next(s for s in slots if s['key']=='joint');loaded=load_checkpoint(pathlib.Path(s['checkpoint']),spec,expected_kind='canonical',expected_stage='T3');assert loaded.model_state_sha256==s['model_tensor_sha256']
write('evidence/runtime_acceptance.json',{'utc':utc(),'status':'PASS','actual_original_Volume3DLoader':results,'Joint_strict_checkpoint_load':'PASS','model_forward_calls':0,'GPU_used':False})
cohort=read(R/'private/cohort.before_decode.json');maxvox=max(int(float(c['metadata']['final_numslices']))*int(float(c['metadata']['final_square']))**2 for c in cohort);print('max metadata voxels',maxvox,'estimated GiB',maxvox*32/1024**3);print('runtime acceptance PASS')
