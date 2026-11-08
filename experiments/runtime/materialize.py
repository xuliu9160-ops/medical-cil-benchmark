"""Restore the exact remcil version for an experiment, without importing ML code."""
import hashlib
import json
from pathlib import Path


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root.resolve()):
        raise ValueError(f'Path outside runtime source directory: {relative}')
    return path


def _template_catalog():
    store = Path(__file__).resolve().parent
    return store, json.loads((store / 'template_catalog.json').read_text())


def template_path(package, relative):
    """Locate a template's single stored copy before path binding."""
    store, catalog = _template_catalog()
    relative = str(relative)
    if package not in catalog['packages']:
        raise ValueError(f'Unknown template package: {package}')
    root = store.parent / package / 'templates'
    inline = _inside(root, relative)
    record = catalog['packages'][package].get(relative)
    if record is None:
        if not inline.is_file():
            raise FileNotFoundError(inline)
        return inline
    if inline.exists():
        raise ValueError(f'Template has both an inline and a shared copy: {relative}')
    source = _inside(store / 'template_files', record['source'])
    if hashlib.sha256(source.read_bytes()).hexdigest() != catalog['sources'][record['source']]:
        raise ValueError(f'Shared template checksum mismatch: {record["source"]}')
    return source


def expand_templates(package, destination):
    """Restore unique and shared templates at their original paths and modes.

    Check every source and destination before creating the new workspace. The
    caller can then bind local paths and restore its versioned Python runtime.
    """
    store, catalog = _template_catalog()
    if package not in catalog['packages']:
        raise ValueError(f'Unknown template package: {package}')
    destination = Path(destination).resolve()
    if destination.exists():
        raise FileExistsError(f'Refusing existing template workspace: {destination}')
    original = store.parent / package / 'templates'
    pending = {}
    for source in sorted(original.rglob('*')):
        if not source.is_file() or '__pycache__' in source.parts or source.suffix == '.pyc' or source.name == '.DS_Store':
            continue
        relative = str(source.relative_to(original))
        _inside(original, relative)
        mode = 0o755 if source.stat().st_mode & 0o111 else 0o644
        pending[_inside(destination, relative)] = (source.read_bytes(), mode)
    for relative, record in catalog['packages'][package].items():
        target = _inside(destination, relative)
        if target in pending:
            raise ValueError(f'Template has both an inline and a shared copy: {relative}')
        source = template_path(package, relative)
        mode = record['mode']
        if mode not in (0o644, 0o755):
            raise ValueError(f'Unsupported template file mode: {mode}')
        pending[target] = (source.read_bytes(), mode)
    destination.mkdir(parents=True)
    for path, (content, mode) in pending.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
        path.chmod(mode)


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
