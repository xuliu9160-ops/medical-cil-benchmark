#!/usr/bin/env python3
"""CPU paired retention/operating-point analysis of aligned, frozen predictions."""
import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np


def require(condition, message):
    if not condition:
        raise ValueError(message)


def rank(y, p):
    # Unit weights give the same tie-aware AP/AUROC as the bootstrap routine.
    return weighted_rank(y, p, np.ones((1, len(y)), dtype=float))[0]


def weighted_rank(y, p, weights):
    """Original tie-aware weighted AP/AUROC calculation, in 128-draw batches."""
    if not len(y):
        return np.full((len(weights), 2), np.nan)
    order = np.argsort(-p, kind="stable")
    values, y = p[order], y[order]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    result = []
    for begin in range(0, len(weights), 128):
        w = weights[begin:begin + 128, order].astype(float)
        pos = np.add.reduceat(w * y, starts, axis=1)
        neg = np.add.reduceat(w * (1 - y), starts, axis=1)
        tp, fp = np.cumsum(pos, axis=1), np.cumsum(neg, axis=1)
        positive, negative = tp[:, -1], fp[:, -1]
        with np.errstate(divide="ignore", invalid="ignore"):
            ap = (np.divide(tp, tp + fp, out=np.zeros_like(tp), where=tp + fp > 0) * pos).sum(1) / positive
            auc = (pos * (negative[:, None] - fp + .5 * neg)).sum(1) / (positive * negative)
        result.append(np.column_stack([ap, auc]))
    return np.concatenate(result)


def cluster_weights(patients, seed, mode, repetitions):
    # Draw from the FULL cohort before applying any disease/label-view mask.
    population, inverse = np.unique(patients, return_inverse=True)
    rng = np.random.default_rng(seed)
    dtype = np.uint16 if len(population) <= np.iinfo(np.uint16).max else np.uint32
    if mode == "multinomial":
        w = rng.multinomial(len(population), np.full(len(population), 1 / len(population)), size=repetitions).astype(dtype)
    else:
        w = np.empty((repetitions, len(population)), dtype=dtype)
        for i in range(repetitions):
            w[i] = np.bincount(rng.integers(0, len(population), len(population)), minlength=len(population))
    return w[:, inverse], population


def interval(draws, repetitions):
    valid = draws[np.isfinite(draws)]
    # Preserve the original requirement: >= 90% valid, no redraw of degeneracy.
    bounds = np.quantile(valid, [.025, .975], method="linear") if len(valid) >= .9 * repetitions else [np.nan, np.nan]
    return dict(CI_low=bounds[0], CI_high=bounds[1], valid=len(valid), invalid=repetitions - len(valid), repetitions=repetitions)


def divide(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(a, dtype=float) / b


def counts(weights, indicator):
    # Integer multiplicities, floating accumulation: no small-integer overflow.
    return weights[:, indicator].sum(axis=1, dtype=float)


def load_source(spec, config_dir):
    path = (config_dir / spec["npz"]).resolve()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    for key in ["sample_ids", "patient_ids"]:
        require(key in arrays, f"{path}: missing {key}")
        require(arrays[key].ndim == 1 and arrays[key].dtype.kind in "USiu", f"{key}: use one-dimensional string/integer IDs")
        require(all(str(v).strip() for v in arrays[key]), f"{key}: blank ID")
    ids, patients = arrays["sample_ids"], arrays["patient_ids"]
    classes = spec["classes"]
    require(len(ids) > 0 and len(ids) == len(patients), "empty cohort or ID length mismatch")
    require(len(np.unique(ids)) == len(ids), "duplicate sample_ids; aggregate CXR images to Study upstream")
    require(classes and len(set(classes)) == len(classes), "empty or duplicate class columns")
    monitored = spec["monitored"]
    require(monitored and len(set(monitored)) == len(monitored) and set(monitored) <= set(classes), "invalid monitored classes")
    shape = (len(ids), len(classes))

    def matrix(key):
        require(key in arrays and arrays[key].shape == shape, f"missing/invalid matrix {key}; expected {shape}")
        require(arrays[key].dtype.kind in "bifu", f"{key}: expected numeric matrix")
        return arrays[key]

    views = {}
    for name, keys in spec["label_views"].items():
        y, mask = matrix(keys["targets"]), matrix(keys["valid_mask"])
        require(np.isin(mask, [0, 1]).all(), f"{name}: mask must be boolean or 0/1")
        mask = mask.astype(bool)
        require(np.isin(y[mask], [0, 1]).all(), f"{name}: observed targets must be 0/1")
        views[name] = (np.where(mask, y, 0).astype(int), mask)
    require(views, "at least one label view required")
    common = spec.get("common_views", [])
    if common:
        require(len(common) >= 2 and len(set(common)) == len(common) and set(common) <= set(views), "invalid common_views")
        mask = np.logical_and.reduce([views[name][1] for name in common])
        for name in common:
            require("common_" + name not in views, "generated common view name collision")
            views["common_" + name] = (views[name][0], mask.copy())
    runs = {}
    indices = [classes.index(name) for name in monitored]
    for run, keys in spec["runs"].items():
        first, final = matrix(keys["first"]), matrix(keys["final"])
        require(np.isfinite(final).all() and ((final >= 0) & (final <= 1)).all(), f"{run}: invalid final probabilities")
        f = first[:, indices]
        require(np.isfinite(f).all() and ((f >= 0) & (f <= 1)).all(), f"{run}: invalid anchor probabilities")
        # Legacy `thresholds` is the original fixed policy. Updated policies must
        # retain the first-stage decision boundary and change only the final one.
        require(not ("thresholds" in keys and ("first_thresholds" in keys or "final_thresholds" in keys)),
                f"{run}: use either thresholds or explicit first/final thresholds")
        if "thresholds" in keys:
            first_thresholds = final_thresholds = keys["thresholds"]
        else:
            require("first_thresholds" in keys and "final_thresholds" in keys,
                    f"{run}: both first_thresholds and final_thresholds are required")
            first_thresholds, final_thresholds = keys["first_thresholds"], keys["final_thresholds"]
        for thresholds in (first_thresholds, final_thresholds):
            require(set(thresholds) == set(monitored), f"{run}: frozen threshold required for each monitored class")
            require(all(isinstance(v, (int, float)) and np.isfinite(v) for v in thresholds.values()), f"{run}: invalid threshold")
        require(isinstance(keys["seed"], int), f"{run}: integer training seed required")
        require(set(keys["anchors"]) == set(monitored) and all(isinstance(v, str) and v for v in keys["anchors"].values()), f"{run}: declare disease-specific anchor stages")
        runs[run] = dict(first=first, final=final, first_thresholds=first_thresholds, final_thresholds=final_thresholds, seed=keys["seed"], anchors=keys["anchors"])
    require(runs, "empty run mapping")
    bootstrap = spec["bootstrap"]
    require(bootstrap["mode"] in ("multinomial", "integers") and isinstance(bootstrap["seed"], int), "invalid bootstrap configuration")
    return path, arrays, classes, monitored, views, runs


def analyze(config, config_dir, output, repetitions):
    arm_rows, pair_rows, support_rows, units, source_losses, identities = [], [], [], {}, {}, {}
    policy_rows, policy_arm_rows, pair_units = [], [], {}

    def record(rows, context, metric, point, draws=None):
        row = dict(context, metric=metric, estimate=float(point))
        if draws is not None:
            row.update(interval(draws, repetitions))
        rows.append(row)

    pairs = [dict(pair, policy=pair.get("policy", "F")) for pair in config["pairs"]]
    require(pairs, "empty pairs")
    seen = set()
    for pair in pairs:
        require(set(pair) == {"pool", "seed", "A", "C", "policy"}, "each pair requires pool, seed, A, C and optional policy")
        require(isinstance(pair["policy"], str) and pair["policy"], "policy must be a nonempty name")
        key = (pair["pool"], pair["seed"], pair["policy"])
        require(key not in seen, "duplicate pool/seed/policy comparison")
        seen.add(key)
    comparisons = config.get("policy_comparisons", [])
    comparison_keys = set()
    for comparison in comparisons:
        require(set(comparison) == {"pool", "seed", "fixed", "updated"}, "policy comparison requires pool, seed, fixed, updated")
        key = tuple(comparison[k] for k in ("pool", "seed", "fixed", "updated"))
        require(key not in comparison_keys and comparison["fixed"] != comparison["updated"], "duplicate/identical policy comparison")
        comparison_keys.add(key)
        require(all((comparison["pool"], comparison["seed"], comparison[k]) in seen for k in ("fixed", "updated")),
                "policy comparison refers to a missing pair")
    loaded = {name: load_source(spec, config_dir) for name, spec in config["sources"].items()}
    require(loaded, "empty sources")
    random_specs = [tuple(sorted(spec["bootstrap"].items())) for spec in config["sources"].values()]
    require(len(set(random_specs)) == len(random_specs), "sources need distinct bootstrap streams")
    for source, (path, arrays, classes, monitored, views, runs) in loaded.items():
        for pair in pairs:
            require(pair["A"] in runs and pair["C"] in runs, f"{source}: pair refers to missing run")
            require(runs[pair["A"]]["seed"] == runs[pair["C"]]["seed"] == pair["seed"], "paired training seeds differ")
        for comparison in comparisons:
            matched = {name: next(p for p in pairs if p["pool"] == comparison["pool"] and p["seed"] == comparison["seed"] and p["policy"] == comparison[name])
                       for name in ("fixed", "updated")}
            for rule in ("A", "C"):
                fixed, updated = [runs[matched[name][rule]] for name in ("fixed", "updated")]
                require(fixed["anchors"] == updated["anchors"] and fixed["first_thresholds"] == updated["first_thresholds"],
                        "policy comparison must preserve first-stage anchors and thresholds")
                require(fixed["first_thresholds"] == fixed["final_thresholds"], "fixed policy must retain original thresholds")
                require(all(np.array_equal(fixed[stage], updated[stage], equal_nan=True) for stage in ("first", "final")),
                        "policy comparison requires identical first/final predictions; only final thresholds may change")
        spec = config["sources"][source]
        w, population = cluster_weights(arrays["patient_ids"], repetitions=repetitions, **spec["bootstrap"])
        identities[source] = dict(npz_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), records=len(arrays["sample_ids"]), patients=len(population), bootstrap=spec["bootstrap"], weights_sha256=hashlib.sha256(w.tobytes()).hexdigest())
        for view, (targets, masks) in views.items():
            for j, disease in enumerate(classes):
                mask, y = masks[:, j], targets[:, j]
                support_rows.append(dict(source=source, view=view, disease=disease, records=len(y), valid=int(mask.sum()), positive=int(y[mask].sum()), negative=int((1 - y[mask]).sum()), patients=len(population), valid_patients=len(np.unique(arrays["patient_ids"][mask]))))
            for run, data in runs.items():
                losses, final_aps = [], []
                for j, disease in enumerate(classes):
                    mask = masks[:, j]
                    y, ww = targets[mask, j], w[:, mask]
                    p = data["final"][mask, j]
                    z, zb = rank(y, p), weighted_rank(y, p, ww)
                    metrics = {"final_AP": (z[0], zb[:, 0]), "final_AUROC": (z[1], zb[:, 1])}
                    final_aps.append(metrics["final_AP"])
                    if disease in monitored:
                        p0 = data["first"][mask, j]
                        f, fb = rank(y, p0), weighted_rank(y, p0, ww)
                        for k, met in enumerate(["AP", "AUROC"]):
                            metrics["first_" + met] = (f[k], fb[:, k])
                            metrics["loss_" + met] = (f[k] - z[k], fb[:, k] - zb[:, k])
                        losses.append(metrics["loss_AUROC"])
                        positive, negative = y == 1, y == 0
                        a = p0 >= data["first_thresholds"][disease]
                        b = p >= data["final_thresholds"][disease]
                        for stage, predictions in [("first", a), ("final", b)]:
                            for met, numerator, denominator in [("sensitivity", positive & predictions, positive), ("specificity", negative & ~predictions, negative), ("flag_rate", predictions, np.ones(len(y), bool))]:
                                metrics[stage + "_" + met] = (divide(numerator.sum(), denominator.sum()), divide(counts(ww, numerator), counts(ww, denominator)))
                        for met, numerator in [("lost", positive & a & ~b), ("gained", positive & ~a & b)]:
                            metrics[met + "_count"] = (int(numerator.sum()), None)
                            metrics[met + "_proportion"] = (divide(numerator.sum(), positive.sum()), divide(counts(ww, numerator), counts(ww, positive)))
                        for met in ["sensitivity", "specificity", "flag_rate"]:
                            metrics[met + "_change"] = tuple(last - first for last, first in zip(metrics["final_" + met], metrics["first_" + met]))
                    context = dict(source=source, view=view, run=run, seed=data["seed"], disease=disease, anchor=data["anchors"].get(disease, ""))
                    for metric, (point, draws) in metrics.items():
                        record(arm_rows, context, metric, point, draws)
                    units[source, view, run, disease] = metrics
                context = dict(source=source, view=view, run=run, seed=data["seed"], disease="macro_all_classes")
                ap = (np.mean([x[0] for x in final_aps]), np.mean([x[1] for x in final_aps], axis=0))
                units[source, view, run, "macro_all_classes"] = {"final_macro_AP": ap}
                record(arm_rows, context, "final_macro_AP", *ap)
                source_losses[source, view, run] = (np.array([x[0] for x in losses]), np.stack([x[1] for x in losses]))
            for pair in pairs:
                context = dict(source=source, view=view, **pair)
                for disease in classes + ["macro_all_classes"]:
                    a, c = [units[source, view, pair[rule], disease] for rule in ("A", "C")]
                    for field in a:
                        if field.endswith("_count") or field.startswith("first_"):
                            continue
                        sign = -1 if field.startswith("loss_") or field in ("lost_proportion", "final_macro_AP") else 1
                        metric = {"loss_AP": "retention_AP_benefit", "loss_AUROC": "retention_AUROC_benefit", "lost_proportion": "L_A_minus_L_C", "final_macro_AP": "macro_AP_cost", "sensitivity_change": "net_sensitivity_C_minus_A"}.get(field, field + "_C_minus_A")
                        if pair["A"] == pair["C"]:
                            point = 0. if np.isfinite(a[field][0]) else np.nan
                            draws = np.where(np.isfinite(a[field][1]), 0., np.nan)
                        else:
                            point, draws = [sign * (cv - av) for av, cv in zip(a[field], c[field])]
                        record(pair_rows, dict(context, disease=disease), metric, point, draws)
                        pair_units[source, view, pair["pool"], pair["seed"], pair["policy"], disease, metric] = (point, draws)
            for comparison in comparisons:
                for disease in classes + ["macro_all_classes"]:
                    prefix = (source, view, comparison["pool"], comparison["seed"])
                    fixed_metrics = {key[-1]: value for key, value in pair_units.items()
                                     if key[:4] == prefix and key[4] == comparison["fixed"] and key[5] == disease}
                    for metric, fixed in fixed_metrics.items():
                        updated = pair_units[prefix + (comparison["updated"], disease, metric)]
                        # Both operands use the same source bootstrap weights.
                        point, draws = updated[0] - fixed[0], updated[1] - fixed[1]
                        record(policy_rows, dict(source=source, view=view, **comparison, disease=disease), metric, point, draws)
                    matching = {name: next(p for p in pairs if p["pool"] == comparison["pool"] and p["seed"] == comparison["seed"] and p["policy"] == comparison[name])
                                for name in ("fixed", "updated")}
                    for rule in ("A", "C"):
                        fixed_run, updated_run = [matching[name][rule] for name in ("fixed", "updated")]
                        fixed = units[source, view, fixed_run, disease]
                        updated = units[source, view, updated_run, disease]
                        for metric in fixed:
                            if not (metric.endswith(("_count", "_proportion", "_change")) or metric in ("final_sensitivity", "final_specificity", "final_flag_rate")):
                                continue
                            point = updated[metric][0] - fixed[metric][0]
                            draws = None if fixed[metric][1] is None else updated[metric][1] - fixed[metric][1]
                            record(policy_arm_rows, dict(source=source, view=view, **comparison, rule=rule, fixed_run=fixed_run, updated_run=updated_run, disease=disease), metric, point, draws)
    # Independently drawn source arrays are aligned by replicate index; recompute max each draw.
    for view, mapping in config.get("combined_views", {}).items():
        require(len(mapping) == 2 and set(mapping) == set(loaded), "four-cell combination requires both sources")
        require(all(len(loaded[s][3]) == 2 for s in mapping), "four-cell combination needs two monitored diseases per source")
        for source, label_view in mapping.items():
            require(label_view in loaded[source][4], f"unknown combined label view {label_view}")
        for pair in pairs:
            combined = {}
            for rule in ("A", "C"):
                run = pair[rule]
                vals = [source_losses[source, label_view, run] for source, label_view in mapping.items()]
                points, draws = np.concatenate([v[0] for v in vals]), np.concatenate([v[1] for v in vals])
                for met, fun in [("Fmean", np.mean), ("Fws", np.max)]:
                    combined[rule, met] = (fun(points), fun(draws, axis=0))
                    record(arm_rows, dict(source="combined", view=view, run=run, seed=pair["seed"], pool=pair["pool"], disease="four_cell", rule=rule), met, *combined[rule, met])
            for met in ("Fmean", "Fws"):
                a, c = combined["A", met], combined["C", met]
                if pair["A"] == pair["C"]:
                    point = 0. if np.isfinite(a[0]) else np.nan
                    draws = np.where(np.isfinite(a[1]), 0., np.nan)
                else:
                    point, draws = a[0] - c[0], a[1] - c[1]
                record(pair_rows, dict(source="combined", view=view, **pair, disease="four_cell"), met + "_benefit", point, draws)
    summaries = []
    groups = {}
    for row in pair_rows:
        key = tuple(row[name] for name in ["source", "view", "pool", "policy", "disease", "metric"])
        groups.setdefault(key, []).append(row)
    for key, rows in groups.items():
        values = np.array([row["estimate"] for row in rows])
        summaries.append(dict(zip(["source", "view", "pool", "policy", "disease", "metric"], key), n_seed=len(rows), finite_seeds=int(np.isfinite(values).sum()), mean=np.mean(values), sample_SD=np.std(values, ddof=1) if len(values) > 1 else np.nan))
    output.mkdir(parents=True, exist_ok=False)
    for name, rows in [("arm_metrics", arm_rows), ("paired_metrics", pair_rows), ("policy_metrics", policy_rows), ("policy_arm_metrics", policy_arm_rows), ("paired_seed_summary", summaries), ("label_support", support_rows)]:
        fields = list(dict.fromkeys(key for row in rows for key in row))
        with (output / (name + ".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (output / "input_identity.json").write_text(json.dumps(dict(repetitions=repetitions, sources=identities), indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repetitions", type=int, default=10000)
    args = parser.parse_args()
    output = args.output.resolve()
    repo = Path(__file__).resolve().parents[2]
    require(not output.exists() and not output.is_relative_to(repo), "output must be a new directory outside this repository")
    require(args.repetitions >= 10, "at least 10 bootstrap draws required (publication default: 10000)")
    config = json.loads(args.config.read_text())
    analyze(config, args.config.resolve().parent, output, args.repetitions)
    print(output)


if __name__ == "__main__":
    main()
