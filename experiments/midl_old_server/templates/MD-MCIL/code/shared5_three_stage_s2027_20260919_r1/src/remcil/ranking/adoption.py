"""Shared T0 RB reference reuse, not post-CR models or online DER++ states."""
import copy,hashlib,os,shutil,json
from pathlib import Path
import torch
from remcil.compensation.visibility import first_open


def adopt_anchor(runner,source,descriptor):
    if not source.consolidation_complete or not source.method_name.startswith('rb_'):
        raise ValueError('ranking anchor must be a complete RB T0 boundary')
    if source.run_provenance:
        old=dict(source.run_provenance['method_hyperparameters']);new=runner.method.config.hyperparameters()
        old.pop('variant',None);new.pop('variant',None)
        if old!=new:raise ValueError('RB T0 reference configuration differs beyond variant')
    state=copy.deepcopy(source.method_state)
    if state['phase']!='complete' or state['stage_index']!=0 or state['events']!=0:
        raise ValueError('ranking anchor has post-T0 history')
    expected={k for k,t in first_open(runner.spec).items() if t==0}
    if set(state['cells'])!=expected:raise ValueError('ranking anchor legal cells mismatch')
    if len(state['objects'])>runner.method.config.capacity:raise ValueError('ranking anchor over budget')
    for cell in state['cells'].values():
        if cell['reference_model_hash']!=source.model_state_sha256:raise ValueError('ranking reference model differs from T0')
    src=Path(descriptor['canonical']).parent.parent/'memory/objects'
    dst=runner.layout.root/'memory/objects';dst.mkdir(parents=True,exist_ok=True)
    for key,obj in state['objects'].items():
        path=src/(key+'.pt');target=dst/path.name
        x=torch.load(path,map_location='cpu',weights_only=True)
        if hashlib.sha256(x.contiguous().numpy().tobytes()).hexdigest()!=obj['tensor_sha256']:
            raise ValueError('ranking anchor object mismatch')
        if target.exists():
            y=torch.load(target,map_location='cpu',weights_only=True)
            if not torch.equal(x,y):raise ValueError('existing imported image differs')
        else:
            try:os.link(path,target)
            except OSError:shutil.copy2(path,target)
    # Immutable objects can use hard links; optimizer/method mutable state is private.
    runner.method.load_state_dict(state)
    srcroot=src.parent.parent
    diag=srcroot/'diagnostics/ranking_T0.json'
    dest=runner.layout.root/'diagnostics/ranking_T0.json';dest.parent.mkdir(parents=True,exist_ok=True)
    data=json.loads(diag.read_text());data.update(physical_reference_method=data["method"],method=runner.method.name,reference_imported_from=str(srcroot))
    dest.write_text(json.dumps(data,indent=2)+"\n")
