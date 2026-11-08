#!/usr/bin/env python3
"""Development-only configuration selection, including equal-source AP.

All scores use fractions. Test outcomes are deliberately not accepted by select().
"""
import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean


OBJECTIVES = {
    "max_mAP": ("dev_mAP", -1),
    "constrained": ("dev_mAP", -1),
    "max_source_balanced_AP": ("dev_source_balanced_AP", -1),
    "max_macro_AUROC": ("dev_macro_AUROC", -1),
    "max_source_balanced_AUROC": ("dev_source_balanced_AUROC", -1),
    "min_AP_F": ("dev_AP_forgetting", 1),
    "min_Fmean": ("dev_Fmean", 1),
}


def source_balanced_average(cells, metric="AP", sources=("native_2d", "native_3d")):
    """Mean within each source, then equal mean across the declared sources.

    Supply one observed class/source cell per row, with source, class_id and the
    requested metric. Missing/undefined cells are errors, not silently dropped.
    The final four-stage setting contains 5 CXR and 18 CT cells.
    """
    if not cells or not sources or len(set(sources)) != len(sources):
        raise ValueError("nonempty cells and unique sources required")
    seen, groups = set(), {source: [] for source in sources}
    for row in cells:
        key = row["source"], row["class_id"]
        if key in seen or key[0] not in groups:
            raise ValueError("duplicate cell or undeclared source")
        seen.add(key)
        value = row[metric]
        if not finite(value):
            raise ValueError("every included source/class metric must be finite")
        groups[key[0]].append(float(value))
    if any(not values for values in groups.values()):
        raise ValueError("each declared source needs observed cells")
    return mean(mean(values) for values in groups.values())


def finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def select(rows, criterion="max_mAP", epsilon=0.02):
    """Original 1e-12 objective/loss ties, then lexical configuration key.

    Missing mAP or worst-cell loss in any candidate makes the problem
    indeterminate. No feasible candidate remains NO_FEASIBLE, without fallback.
    """
    if criterion not in OBJECTIVES:
        raise ValueError(f"unknown criterion: {criterion}")
    if not finite(epsilon) or epsilon < 0:
        raise ValueError("epsilon must be a nonnegative fraction")
    keys = [r["config_key"] for r in rows]
    if len(set(keys)) != len(keys) or any(not key or key.lower() == "joint" for key in keys):
        raise ValueError("unique non-Joint configuration keys required")
    if not rows or any(not finite(r.get(k)) for r in rows for k in ("dev_mAP", "dev_Fws")):
        return {"status": "INDETERMINATE", "config_key": None}
    candidates = rows
    if criterion == "constrained":
        candidates = [r for r in rows if float(r["dev_Fws"]) <= epsilon]
        if not candidates:
            return {"status": "NO_FEASIBLE", "config_key": None}
    objective, sign = OBJECTIVES[criterion]
    if any(not finite(r.get(objective)) for r in candidates):
        return {"status": "INDETERMINATE", "config_key": None}
    best = min(sign * float(r[objective]) for r in candidates)
    tied = [r for r in candidates if abs(sign * float(r[objective]) - best) <= 1e-12]
    lowest_loss = min(float(r["dev_Fws"]) for r in tied)
    winner = min((r for r in tied if abs(float(r["dev_Fws"]) - lowest_loss) <= 1e-12), key=lambda r: r["config_key"])
    return {"status": "SELECTED", "config_key": winner["config_key"],
            "dev_mAP": float(winner["dev_mAP"]), "dev_Fws": float(winner["dev_Fws"]),
            "objective": objective, "objective_value": float(winner[objective])}


def load_candidates(path):
    with Path(path).open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    seen = set()
    for row in rows:
        identity = row["run_id"]
        if identity in seen:
            raise ValueError(f"duplicate candidate run: {identity}")
        seen.add(identity)
        row["seed"] = int(row["seed"])
        row["candidate_sets"] = [x.strip() for x in row["candidate_sets"].split("|")]
        for key in list(row):
            if key.startswith("dev_"):
                row[key] = float(row[key]) if row[key] else None
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="candidate CSV; see results/selection")
    parser.add_argument("--condition", required=True, help="exact candidate_sets member, e.g. 'Pool 14'")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--criterion", choices=OBJECTIVES, default="constrained")
    parser.add_argument("--epsilon", type=float, default=0.02)
    args = parser.parse_args()
    rows = [row for row in load_candidates(args.input) if args.condition in row["candidate_sets"] and row["seed"] == args.seed]
    print(json.dumps(select(rows, args.criterion, args.epsilon), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
