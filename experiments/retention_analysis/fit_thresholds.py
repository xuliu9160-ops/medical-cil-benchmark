#!/usr/bin/env python3
"""Fit and freeze first/final thresholds from internal-development predictions."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np

from analyze import load_source, require


def thresholds(y, p):
    """Original empirical threshold rule; predictions are positive when p >= t.

    sensitivity90: largest empirical threshold with sensitivity >= .90.
    Youden: maximize sensitivity + specificity - 1, break 1e-12 ties by
    specificity, then the larger threshold. Unsupported labels return None.
    """
    y, p = np.asarray(y), np.asarray(p)
    require(y.ndim == p.ndim == 1 and y.shape == p.shape, "threshold inputs must be aligned vectors")
    require(np.isin(y, [0, 1]).all(), "observed targets must be binary")
    if not len(y) or not y.sum() or y.sum() == len(y) or not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
        return {"sensitivity90": None, "youden": None}
    candidates = np.r_[0, np.unique(p), np.nextafter(float(p.max()), np.inf)]
    order = np.argsort(p)
    sorted_p, sorted_y = p[order], y[order]
    cumulative = np.r_[0, np.cumsum(sorted_y)]
    index = np.searchsorted(sorted_p, candidates, side="left")
    tp, tn = sorted_y.sum() - cumulative[index], index - cumulative[index]
    sensitivity, specificity = tp / sorted_y.sum(), tn / (len(y) - sorted_y.sum())
    valid = np.flatnonzero(sensitivity >= .90)
    j = sensitivity + specificity - 1
    tied = np.flatnonzero(np.abs(j - j.max()) <= 1e-12)
    best = max(tied, key=lambda k: (specificity[k], candidates[k]))
    return {"sensitivity90": float(candidates[valid[-1]]), "youden": float(candidates[best])}


def fit(config, config_dir):
    require(config.get("partition") == "internal_development", "fit only on an explicitly declared internal_development partition")
    result = {"partition": "internal_development", "sources": {}, "inputs": {},
              "comparison": "p >= threshold", "external_labels_used": False}
    for source, original in config["sources"].items():
        spec = copy.deepcopy(original)
        require("fit_view" in spec and spec["fit_view"] in spec["label_views"], "declare one internal fit_view")
        # Reuse all row, mask, probability and anchor checks without fitting or
        # inspecting any external source. Placeholder boundaries are not used.
        for run in spec["runs"].values():
            run.pop("first_thresholds", None)
            run.pop("final_thresholds", None)
            run["thresholds"] = dict.fromkeys(spec["monitored"], 0.)
        spec.setdefault("bootstrap", {"seed": 0, "mode": "integers"})
        path, arrays, classes, monitored, views, runs = load_source(spec, config_dir)
        target, mask = views[spec["fit_view"]]
        fitted = {}
        for run_id, run in runs.items():
            values = {criterion: {"first_thresholds": {}, "final_thresholds": {}} for criterion in ("sensitivity90", "youden")}
            support = {}
            for disease in monitored:
                j = classes.index(disease)
                observed = mask[:, j]
                y = target[observed, j]
                support[disease] = {"records": int(observed.sum()), "positive": int(y.sum()),
                                    "negative": int(len(y) - y.sum()),
                                    "patients": int(len(np.unique(arrays["patient_ids"][observed])))}
                for stage in ("first", "final"):
                    for criterion, threshold in thresholds(y, run[stage][observed, j]).items():
                        values[criterion][stage + "_thresholds"][disease] = threshold
            fitted[run_id] = {"seed": run["seed"], "anchors": run["anchors"], "fit_view": spec["fit_view"],
                              "support": support, "criteria": values}
        result["sources"][source] = fitted
        result["inputs"][source] = {"npz_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                    "records": len(arrays["sample_ids"]), "patients": len(np.unique(arrays["patient_ids"]))}
    require(result["sources"], "no internal development sources")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path, help="new frozen JSON file")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    result = fit(config, args.config.resolve().parent)
    result["config_sha256"] = hashlib.sha256(args.config.read_bytes()).hexdigest()
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    print(args.output)


if __name__ == "__main__":
    main()
