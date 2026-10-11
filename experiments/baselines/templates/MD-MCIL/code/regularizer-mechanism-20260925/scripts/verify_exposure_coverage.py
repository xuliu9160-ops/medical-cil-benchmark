#!/usr/bin/env python3
"""Post-hoc exposure verification without training, inference, or source edits."""
import argparse
import json
from pathlib import Path
from exposure_coverage import verify_suite_exposures, ExposureCoverageError


def main():
    p=argparse.ArgumentParser();p.add_argument('--suite',type=Path,required=True)
    p.add_argument('--output',type=Path,help='new output file; existing reports are never overwritten')
    a=p.parse_args()
    try:result=verify_suite_exposures(json.loads(a.suite.read_text()))
    except (ExposureCoverageError,FileNotFoundError) as error:
        print(json.dumps({'status':'INCOMPLETE','error':str(error)},indent=2));return 2
    if a.output:
        with a.output.open('x') as handle:json.dump(result,handle,indent=2);handle.write('\n')
    print(json.dumps(result,indent=2));return 0

if __name__=='__main__':raise SystemExit(main())
