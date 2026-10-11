"""Explicit relocation and declared smoke-only row overlay; frozen bytes stay intact."""
from dataclasses import asdict, replace
from pathlib import Path
import hashlib
import json
from remcil.training.manifest_provider import ManifestDataProvider


def row_fingerprint(row):
    return hashlib.sha256(json.dumps(asdict(row), sort_keys=True, separators=(',', ':')).encode()).hexdigest()


class RuntimeManifestProvider(ManifestDataProvider):
    def __init__(self, *args, runtime_paths, **kwargs):
        if set(runtime_paths) != {'prefix_map', 'allowed_cache_root', 'overlay'}:
            raise ValueError('runtime_paths must declare prefix_map, allowed_cache_root, overlay')
        self.mapping = dict(runtime_paths['prefix_map'])
        self.allowed_cache = Path(runtime_paths['allowed_cache_root']).resolve()
        self.overlay = runtime_paths['overlay']
        self.path_evidence = {}
        if kwargs.get('limit_rows') is not None or kwargs.get('allow_missing_volumes', False):
            raise ValueError('Implicit truncation and placeholders are forbidden')
        super().__init__(*args, **kwargs)
        for loader in self.loaders.values():
            if loader.cache_root is None or not Path(loader.cache_root).resolve().is_relative_to(self.allowed_cache):
                raise ValueError('Explicit cache root is required inside the approved cache directory')

    def relocate(self, value, source):
        p = Path(value)
        if not value or '..' in p.parts:
            raise ValueError('Empty/traversing processed path refused')
        if p.is_absolute():
            mapped = None
            for old, new in self.mapping.items():
                if value == old or value.startswith(old + '/'):
                    mapped = new + value[len(old):]
                    break
            if mapped is None:
                if p.is_relative_to(self.allowed_cache):
                    mapped = str(p)
                else:
                    raise ValueError('Unknown absolute processed_path prefix: ' + value)
            p = Path(mapped)
        else:
            if p.parts[0] != source:
                raise ValueError('Relative cache path does not match source')
            p = Path(self.loaders[source].cache_root) / p
        if not p.resolve().is_relative_to(self.allowed_cache):
            raise ValueError('Mapped cache path escapes approved cache root')
        return str(p)

    def _rows(self, name):
        # Original provider verifies each Parquet hash before decoding included rows.
        rows = super()._rows(name)
        source = 'native_2d' if name.startswith('mimic_') else 'native_3d'
        selection = None
        if self.overlay is not None:
            if name not in self.overlay or not name.endswith('_train'):
                raise ValueError('Smoke overlay permits only its explicitly selected train manifests')
            selection = self.overlay[name]
            if len(selection) != 2:
                raise ValueError('Smoke requires exactly two declared rows per source')
            selected = []
            for binding in selection:
                matches = [r for r in rows if r.processed_checksum == binding['sha256'] and row_fingerprint(r) == binding['row_fingerprint']]
                if len(matches) != 1:
                    raise ValueError('Smoke row binding does not uniquely match frozen manifest')
                selected.append(matches[0])
            rows = selected
        output, evidence = [], []
        for i, row in enumerate(rows):
            target = self.relocate(row.processed_path, source)
            if selection is not None:
                binding = selection[i]
                target = binding['path']
                p = Path(target)
                if not p.is_absolute() or not p.is_file():
                    raise FileNotFoundError('Declared smoke NPY missing: ' + target)
                if hashlib.sha256(p.read_bytes()).hexdigest() != row.processed_checksum:
                    raise ValueError('Smoke overlay checksum differs from frozen pixels')
            output.append(replace(row, processed_path=target))
            evidence.append({'manifest': name, 'source': source, 'row_fingerprint': row_fingerprint(row), 'original_path': row.processed_path, 'actual_path': target, 'sha256': row.processed_checksum, 'overlay': selection is not None})
        self.path_evidence[name] = evidence
        return output

    def is_formal_run_ready(self):
        ready, reasons = super().is_formal_run_ready()
        if self.overlay is not None:
            reasons.append('Explicit four-sample overlay: bounded smoke only')
        return not reasons, reasons
