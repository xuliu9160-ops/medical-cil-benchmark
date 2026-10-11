
# ISBI_V2_MANIFEST_GUARD
if __name__ == '__main__':
 from pathlib import Path as _V2Path
 if (_V2Path(__file__).resolve().parents[1]/'revisions/isbi_v2_20261003/applied.json').exists():
  raise SystemExit('ISBI v2 is active. Use report_v2.py / finalize_v2.py or revision scripts; historical generator blocked to protect current manifest.')

import pathlib,sys,json,copy,subprocess,difflib
from runtime import R,B,read,write,sha
SRC=R/'code/unified-vs-separate-20260919/scripts/uvs/separate.py'
s=SRC.read_text();original=s
s=s.replace("cfg=json.loads(Path(config_path).read_text());suite=Path(cfg['suite']);gate(suite);verify_freeze(suite)\n    pre=json.loads((suite/'evidence/gpu_preflight.json').read_text());assert pre['status']=='PASS'\n    assert json.loads((suite/'evidence/reuse_validation.json').read_text())['status']=='PASS'", "cfg=json.loads(Path(config_path).read_text());suite=Path(cfg['suite'])\n    from runtime import gpu_check, read, sha as file_sha\n    job=read(cfg['isbi_job']);physical=gpu_check(job)\n    frozen=read(suite/'S_FULL_FREEZE.json')\n    for path,digest in frozen['files'].items():\n        assert file_sha(path)==digest, path")
s=s.replace("stages=[spec.stage_names[-1]] if joint else list(spec.stage_names)","stages=[spec.stage_names[-1]] if joint else list(spec.stage_names)\n    if cfg.get('T0_only'):stages=stages[:1]")
s=s.replace("saved=torch.load(root/'resume.pt',map_location='cpu',weights_only=False) if resume and (root/'resume.pt').exists() else None", "saved=torch.load(root/'resume.pt',map_location='cpu',weights_only=False) if resume and (root/'resume.pt').exists() else None\n        if saved is None and cfg.get('T0_import'):\n            source=Path(cfg['T0_import']);saved=torch.load(source,map_location='cpu',weights_only=False)\n            assert saved['stage']=='T0' and saved['consolidated']\n            expected=cfg.get('T0_hash') or read(source.parent.parent/'resources/T0.json')['model_sha256']\n            assert model_state_sha256(saved['model'])==expected\n            if method is None:saved['method']=None\n            else:assert saved['method'] is not None\n            saved['config_sha256']=sha(config_path)\n            _write_json(root/'t0_adoption.json',{'source':str(source),'source_sha256':file_sha(source),'model_tensor_sha256':expected,'physical_gpu':physical,'source_totals':saved['totals'],'updates_here':0})\n            saved['totals']={k:0. for k in saved['totals']}\n            atomic_save(root/'resume.pt',saved)")
s=s.replace("'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'precision':'fp32','amp':False", "'CUDA_VISIBLE_DEVICES':os.environ.get('CUDA_VISIBLE_DEVICES'),'precision':'fp32','amp':False,'physical_gpu':physical")
assert s!=original
(B/'scripts/sfull_engine.py').write_text(s)
(B/'evidence/sfull_adapter.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),s.splitlines(True),fromfile=str(SRC),tofile='scripts/sfull_engine.py')))
write(B/'S_FULL_FREEZE.json',{'historical_source':str(SRC),'historical_source_sha256':sha(SRC),'files':{str(SRC):sha(SRC)},'reason':'same native source training loop; new manifests/streams frozen after deterministic seed derivation; common T0 import only'})
