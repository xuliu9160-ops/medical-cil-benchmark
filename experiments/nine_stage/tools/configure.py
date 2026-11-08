"""Copy the nine-stage runtime to a new directory and bind local input paths."""
import argparse
import json
import re
import shutil
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ('work', 'inputs', 'cache', 'mimic', 'ctrate'):
        parser.add_argument('--' + key, required=True, type=Path)
    args = parser.parse_args()
    work = args.work.resolve()
    if work.exists():
        parser.error('--work must be a new directory')
    values = {key.upper(): str(value.resolve()) for key, value in vars(args).items()}
    package = Path(__file__).resolve().parents[1]
    shutil.copytree(package / 'templates', work)
    sys.path.insert(0, str(package.parent / 'runtime'))
    from materialize import expand_runtime
    expand_runtime('nine_stage', work)
    # Replace JSON string values structurally, so spaces and quotes in paths are safe.
    def bind(value):
        if isinstance(value, dict):
            return {key: bind(item) for key, item in value.items()}
        if isinstance(value, list):
            return [bind(item) for item in value]
        if isinstance(value, str):
            for key, replacement in values.items():
                value = value.replace('${' + key + '}', replacement)
            if re.search(r'\$\{[A-Z_]+\}', value):
                raise ValueError('unresolved path placeholder: ' + value)
        return value
    for path in (work / 'configs').glob('*.json'):
        path.write_text(json.dumps(bind(json.loads(path.read_text())), indent=2) + '\n')
    (work / 'paths.json').write_text(json.dumps(values, indent=2) + '\n')
    for directory in ('outputs/analysis', 'evidence', 'initialization'):
        (work / directory).mkdir(parents=True, exist_ok=True)
    print(work)


if __name__ == '__main__':
    main()
