"""Bind a new local rerun after CPU preparation; does not claim GPU qualification."""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
from common import *


def main():
    if (N / 'freeze.json').exists() or any((N / 'outputs').rglob('*.pt')):
        raise RuntimeError('Refusing to re-freeze an existing run')
    assert read(N / 'evidence/preparation.json')['status'] == 'PASS'
    order = read(N / 'evidence/expected_epoch_orders.json')
    assert order['status'] == 'PASS' and len(order['rows']) == 90
    files = {}
    for folder in ('scripts', 'code', 'configs', 'protocols', 'initialization'):
        for path in (N / folder).rglob('*'):
            if path.is_file() and path.suffix != '.pyc':
                files[str(path.relative_to(N))] = sha(path)
    for name in ('protocol.json', 'source_protocol.json', 'paths.json',
                 'run_matrix.frozen.csv', 'budget.json', 'analysis_plan.json',
                 'evidence/preparation.json', 'evidence/expected_epoch_orders.json'):
        files[name] = sha(N / name)
    write(N / 'freeze.json', dict(status='FROZEN', utc=utc(), files=files,
          scope='Local rerun: six configurations, nine stages, seed 2027',
          gpu_qualification_performed=False))
    (N / 'freeze.sha256').write_text(sha(N / 'freeze.json') + '  freeze.json\n')
    print('LOCAL_FREEZE_COMPLETE')


if __name__ == '__main__':
    main()
