#!/usr/bin/env python3
"""One-shot read-only queue status; no monitoring loop or process signalling."""
import argparse,json
from pathlib import Path

def main(path):
    path=Path(path).resolve();suite=json.loads(path.read_text());root=Path(suite['root'])
    state=json.loads((root/'queue_state.json').read_text())
    print('Suite:',suite['suite_id'],'|',state['status'])
    controller=root/'controller.json'
    if controller.exists():print('Controller:',json.loads(controller.read_text())['process'])
    for dependency in state.get('joint_dependencies',[]):print('Joint:',dependency['name'],dependency['state'],dependency['live_processes'])
    for task in suite['tasks']:
        row=state['tasks'][task['id']]
        print(f"{task['id']:27} {row['status']:20} GPU={row.get('gpu','-')} PID={row.get('process',{}).get('pid','-') if row.get('process') else '-'}")
    print('Queue state:',root/'queue_state.json');print('Logs:',root/'logs');print('Results:',root/'independent_runs');print('Reports:',root/'reports')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--suite',required=True);main(p.parse_args().suite)
