#!/usr/bin/env python3
"""Prepare private CheXpert/RAD cohorts from official files; no model inference."""
import argparse
import importlib.util
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="source", required=True)
    for source in ("cxr", "ct"):
        sub = commands.add_parser(source)
        sub.add_argument("--root", type=Path, required=True, help="Official image/volume directory")
        sub.add_argument("--output", type=Path, required=True, help="New private directory outside the repository")
        sub.add_argument("--cohort-profile", choices=("paper", "synthetic"), default="paper")
        if source == "cxr":
            sub.add_argument("--labels", type=Path, required=True, help="Official groundtruth.csv with Study column")
            sub.add_argument("--image-labels", type=Path, required=True, help="Official test_labels.csv with Path column")
        else:
            sub.add_argument("--record", type=Path, required=True, help="Official Zenodo record 6406114 JSON with file sizes/MD5")
    args = parser.parse_args()
    path = Path(__file__).resolve().parents[1] / "experiments/external_evaluation/data.py"
    spec = importlib.util.spec_from_file_location("external_cohort_data", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if args.source == "cxr":
        cohort = module.prepare_cxr(args.root, args.labels, args.image_labels, args.output, cohort_profile=args.cohort_profile)
    else:
        cohort = module.prepare_ct(args.root, args.record, args.output, cohort_profile=args.cohort_profile)
    print(json.dumps({"cohort": str(args.output.resolve() / "cohort.json"), "source": args.source,
                      "samples": len(cohort["samples"]), "cohort_profile": cohort["cohort_profile"]}))


if __name__ == "__main__":
    main()
