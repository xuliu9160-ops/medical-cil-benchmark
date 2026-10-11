"""Small artifact utilities shared by the visualization entry point."""
import datetime
import hashlib
import json
import os
import tempfile
from pathlib import Path


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def digest(path):
    value = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def atomic_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=path.name, suffix=".partial", dir=path.parent)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def validate_formal_sources(run_root, run_id, method, spec, mapping, config, data_config, registry):
    """A command-line tier label cannot promote pilot checkpoints to formal."""
    from remcil.training.checkpoint import load_checkpoint
    from remcil.training.provenance import check_identity, git_state, validate_freeze
    run_root = Path(run_root)
    identity = json.loads((run_root / 'provenance.json').read_text())
    if identity.get('run_tier') != 'formal' or identity.get('run_id') != run_id or identity.get('method') != method:
        raise ValueError('formal visualization requires the matching formal run provenance')
    if identity['protocol_sha256'] != spec.protocol_sha256 or identity['data_config'] != data_config:
        raise ValueError('visualization protocol/data differ from the formal run')
    if registry is None or Path(registry).resolve() != (run_root.parent / 'registry.jsonl').resolve():
        raise ValueError('formal visualization must append to the run registry')
    current = git_state()
    if current['dirty'] or current['commit'] != identity['git']['commit']:
        raise ValueError('formal visualization must use the clean frozen code release')
    resolved = json.loads((run_root / 'resolved_config.json').read_text())
    validate_freeze(resolved['run']['release_freeze'], identity)
    for stage in spec.stage_names:
        loaded = load_checkpoint(mapping[stage], spec, expected_kind='canonical', expected_stage=stage)
        if loaded.run_provenance is None:
            raise ValueError('checkpoint has no formal provenance')
        check_identity(loaded.run_provenance, identity)
        del loaded
    calibration = load_checkpoint(config['shared_t0_checkpoint'], spec, expected_kind='canonical', expected_stage=spec.stage_names[0])
    provenance = calibration.run_provenance or {}
    if provenance.get('run_tier') != 'formal' or provenance.get('method') != 'vanilla':
        raise ValueError('formal calibration requires formal Vanilla T0')
    for key in ['common_config_sha256','protocol_sha256','data_config','git']:
        if provenance.get(key) != identity.get(key):
            raise ValueError('calibration does not share the formal release')
    return identity
