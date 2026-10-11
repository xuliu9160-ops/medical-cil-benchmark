#!/usr/bin/env python3
"""Portable natural-T0 entry using the selected historical model/runner/method.
No inherited checkpoints are silently substituted. --describe only reads configs.
"""
import argparse,json,sys,os
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--code',type=Path,required=True);p.add_argument('--plan',type=Path,required=True);p.add_argument('--method-config',type=Path,required=True);g=p.add_mutually_exclusive_group(required=True);g.add_argument('--describe',action='store_true');g.add_argument('--freeze-only',action='store_true');g.add_argument('--train',action='store_true');a=p.parse_args()
cfg=json.loads(a.method_config.read_text());plan=json.loads(a.plan.read_text())
if a.describe:
 print(json.dumps({'code':str(a.code),'plan':plan,'method':cfg},indent=2));raise SystemExit(0)
sys.path.insert(0,str(a.code.resolve()/'src'))
from remcil.training.runner import RunPlan
from remcil.training.provenance import run_identity
if cfg.get('study'):
 from remcil.methods.regularizer_study import build
 m=build(cfg['method'],cfg['strength'],cfg.get('variant','original'))
else:
 from remcil.cli.registry import entry_for
 m=entry_for(cfg['method']).from_dict(cfg)
p=RunPlan.from_json(a.plan)
if a.freeze_only:
 ident=run_identity(p.spec,p.config,m,p.data)
 if ident['git']['dirty'] or not ident['git']['commit']:raise SystemExit('Commit selected code in a clean local Git checkout first')
 dest=Path(p.config.release_freeze)
 if dest.exists():raise SystemExit('Use a NEW release_freeze path; historical freeze is not overwritten')
 p.build_provider().assert_formal_ready()
 frozen={'git_commit':ident['git']['commit'],'protocol_sha256':ident['protocol_sha256'],'common_config_sha256':ident['common_config_sha256'],'method_hyperparameters':{m.name:ident['method_hyperparameters']},'data_config':p.data,'readiness':'GO','budget_approval':'user initiated local replay of packaged fixed-budget config; not historical validation','execution':{'cuda_visible_devices':os.environ.get('CUDA_VISIBLE_DEVICES','')},'portability_note':'local identity; no claim of old hardware/checkpoint equivalence'}
 dest.parent.mkdir(parents=True,exist_ok=True);dest.write_text(json.dumps(frozen,indent=2)+'\n');print(dest)
else:p.build_runner(m).run(allow_resume=True)
