#!/usr/bin/env python3
"""Infer new canonical checkpoints and export frozen F/U paired analyses."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/external_evaluation"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("infer", help="one frozen source cohort, all catalog stages")
    run.add_argument("--catalog", type=Path, required=True)
    run.add_argument("--cohort", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--device", default="cpu")
    run.add_argument("--batch-size", type=int)
    run.add_argument("--cohort-profile", choices=("paper", "synthetic"), default="paper")
    merge = commands.add_parser("export", help="bind dev-only choices and thresholds to inference")
    merge.add_argument("--cxr", type=Path, help="CXR inference index.json")
    merge.add_argument("--ct", type=Path, help="CT inference index.json")
    merge.add_argument("--selection", type=Path, required=True)
    merge.add_argument("--thresholds", type=Path, required=True)
    merge.add_argument("--criterion", choices=("sensitivity90", "youden"), default="sensitivity90")
    merge.add_argument("--output", type=Path, required=True)
    merge.add_argument("--cohort-profile", choices=("paper", "synthetic"), default="paper")
    args = parser.parse_args()
    if args.command == "infer":
        from inference import infer
        infer(args.catalog, args.cohort, args.output, args.device, args.batch_size, args.cohort_profile)
    else:
        from export import export
        indices = [path for path in (args.cxr, args.ct) if path is not None]
        if not indices:
            parser.error("export requires --cxr and/or --ct")
        for source in ("cxr", "ct"):
            path = getattr(args, source)
            if path and json.loads(path.read_text()).get("source") != source:
                parser.error("--" + source + " points to another source")
        export(indices, args.selection, args.thresholds, args.output, args.criterion, args.cohort_profile)
    print(args.output)


if __name__ == "__main__":
    main()
