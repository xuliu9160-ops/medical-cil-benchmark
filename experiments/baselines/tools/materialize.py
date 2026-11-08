#!/usr/bin/env python3
"""Prepare a new baseline workspace; no training or inference is started."""
import argparse
import importlib.util
import json
import re
import shutil
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    package = Path(__file__).resolve().parents[1]
    out = args.output.resolve()
    if out.exists():
        parser.error('Output must be a new directory')
    config = json.loads(args.config.read_text())
    config['WORKSPACE'] = str(out)
    for key, value in config.items():
        if not isinstance(value, str) or any(c in value for c in ('\n', "'", '"', '\\')):
            parser.error('Use simple POSIX paths/values: ' + key)
    shutil.copytree(package / 'templates', out,
                    ignore=shutil.ignore_patterns('__pycache__', '*.pyc', '.DS_Store'))
    spec = importlib.util.spec_from_file_location('runtime_sources', package.parent / 'runtime/materialize.py')
    sources = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sources)
    sources.expand_runtime('baselines', out)
    for path in out.rglob('*'):
        if not path.is_file():
            continue
        content = path.read_text()
        for key, value in config.items():
            content = content.replace('@' + key + '@', value)
        unresolved = re.findall(r'@[A-Z][A-Z0-9_]+@', content)
        if unresolved:
            raise ValueError(str(path) + ': unresolved ' + repr(unresolved))
        path.write_text(content)
    # Published plans are historical evidence, never a new run's completion state.
    for plan in list(out.rglob('evaluation_plan.json')):
        target = out / 'historical_snapshots' / plan.relative_to(out)
        target.parent.mkdir(parents=True, exist_ok=True)
        plan.rename(target)
    links = {
        'MD-MCIL/source_data/mimic_cxr_jpg_2.1.0': 'MIMIC_ROOT',
        'MD-MCIL/source_data/ctrate_media': 'CT_ROOT',
        'MD-MCIL/source_data/ctrate_metadata': 'CT_METADATA_ROOT',
        'MD-MCIL/data/CheXpert': 'CHEXPERT_ROOT',
        'MD-MCIL/data/RAD-ChestCT/raw': 'RAD_ROOT',
    }
    for relative, key in links.items():
        path = out / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.symlink_to(config[key], target_is_directory=True)
    python = out / 'MD-MCIL/environment/venv/bin/python'
    python.parent.mkdir(parents=True, exist_ok=True)
    python.symlink_to(config['PYTHON'])
    (out / 'local_paths.json').write_text(json.dumps(config, indent=2) + '\n')
    print(out)


if __name__ == '__main__':
    main()
