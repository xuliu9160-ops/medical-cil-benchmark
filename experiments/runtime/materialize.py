"""Restore the exact remcil version for an experiment, without importing ML code."""
import hashlib
import json
from pathlib import Path


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path outside runtime source directory: {relative}')
    return path


def expand_runtime(package, destination):
    """Restore declared files only; verify content and version identity before writing."""
    store = Path(__file__).resolve().parent
    catalog = json.loads((store / 'catalog.json').read_text())
    if package not in catalog['mounts']:
        raise ValueError(f'Unknown experiment package: {package}')
    pending = []
    for mount, name in catalog['mounts'][package].items():
        version = catalog['versions'][name]
        target = _inside(Path(destination), mount)
        if target.exists():
            raise FileExistsError(f'Refusing existing runtime package: {target}')
        identities = {}
        for relative in version['files']:
            source = version['overrides'].get(relative, 'base/remcil/' + relative)
            content = _inside(store, source).read_bytes()
            digest = hashlib.sha256(content).hexdigest()
            if digest != catalog['sources'][source]:
                raise ValueError(f'Runtime source checksum mismatch: {source}')
            identities[relative] = digest
            pending.append((_inside(target, relative), content))
        identity = json.dumps(identities, sort_keys=True, separators=(',', ':')).encode()
        if hashlib.sha256(identity).hexdigest() != version['sha256']:
            raise ValueError(f'Runtime version identity mismatch: {name}')
    for path, content in pending:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('package', choices=['baselines', 'adaptation_and_robustness', 'nine_stage'])
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    expand_runtime(args.package, args.destination)
