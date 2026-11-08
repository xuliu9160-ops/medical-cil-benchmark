#!/usr/bin/env python3
"""Recompute the paper's core decisions and count-based results (standard library).

This is a numerical replay of released aggregate measurements. It does not
retrain models, recompute per-patient ranks, or resample the original patients.
"""
import argparse
import csv
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "experiments/retention_analysis"))
from selection import OBJECTIVES, load_candidates, select, source_balanced_average

CHECKS = defaultdict(int)


def check(condition, message, group):
    if not condition:
        raise ValueError(message)
    CHECKS[group] += 1


def near(actual, expected, message, group, tolerance=1e-9):
    check(math.isfinite(float(actual)) and math.isfinite(float(expected)) and
          abs(float(actual) - float(expected)) <= tolerance, f"{message}: {actual} != {expected}", group)


def read_csv(base, name):
    with (base / name).open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def verify_manifest(base):
    manifest = json.loads((base / "manifest.json").read_text())
    for record in manifest["files"]:
        path = base / record["path"]
        check(path.resolve().is_relative_to(base.resolve()), "unsafe results manifest path", "provenance")
        check(hashlib.sha256(path.read_bytes()).hexdigest() == record["sha256"],
              f"changed released input: {record['path']}", "provenance")
    return manifest["paper_version"]


def pool_metrics(base):
    """Rebuild the 60 dev/test endpoints from aggregate stage/source/class rows."""
    groups = defaultdict(dict)
    for row in read_csv(base, "selection/pool_stage_metrics.csv"):
        if not row["AP"] or not row["AUROC"]:
            check(int(row["n"]) == 0, "unexpected unsupported observed class", "pool_metrics")
            continue
        identity = row["key"], int(row["seed"]), row["split"]
        key = row["stage"], row["source"], int(row["class_id"])
        check(key not in groups[identity], "duplicate stage/source/class", "pool_metrics")
        groups[identity][key] = {"AP": float(row["AP"]), "AUROC": float(row["AUROC"])}
    points = {}
    legal = {("native_2d", c) for c in (0, 1, 6, 10, 14)} | {("native_3d", c) for c in range(18)}
    for identity, cells in groups.items():
        final = {(source, cls): values for (stage, source, cls), values in cells.items() if stage == "T3"}
        check(set(final) == legal, f"wrong final source/class population: {identity}", "pool_metrics")
        by_class = lambda metric: mean(mean(v[metric] for (source, cid), v in final.items() if cid == c) for c in range(18))
        losses = [cells[("T0" if c == 1 else "T2", source, c)]["AUROC"] - final[source, c]["AUROC"]
                  for c in (1, 10) for source in ("native_2d", "native_3d")]
        old_losses = []
        for c in range(14):
            history = [mean(v["AP"] for (st, source, cls), v in cells.items() if st == stage and cls == c)
                       for stage in ("T0", "T1", "T2") if any(st == stage and cls == c for st, source, cls in cells)]
            old_losses.append(max(history) - mean(v["AP"] for (source, cls), v in final.items() if cls == c))
        final_rows = [dict(source=source, class_id=cls, **v) for (source, cls), v in final.items()]
        points[identity] = dict(mAP=by_class("AP"), macro_AUROC=by_class("AUROC"), Fws=max(losses),
                                Fmean=mean(losses), F_AP=mean(old_losses),
                                source_balanced_AP=source_balanced_average(final_rows),
                                source_balanced_AUROC=source_balanced_average(final_rows, "AUROC"))
    check(len(points) == 120, "expected 60 development and 60 test pool endpoints", "pool_metrics")
    return points


def replay_selection(base):
    candidates = load_candidates(base / "selection/candidates.csv")
    check(len(candidates) == 93, "expected 93 distinct candidate runs", "selection")
    pool = pool_metrics(base)
    for row in candidates:
        losses = [row["dev_loss_" + cell] for cell in ("CM_CXR", "CM_CT", "PE_CXR", "PE_CT")]
        near(max(losses), row["dev_Fws"], "candidate maximum signed loss", "selection")
        near(mean(losses), row["dev_Fmean"], "candidate mean signed loss", "selection")
        if "Pool 20" in row["candidate_sets"]:
            point = pool[row["config_key"], row["seed"], "dev"]
            for published, metric in [("mAP", "mAP"), ("macro_AUROC", "macro_AUROC"),
                                      ("source_balanced_AP", "source_balanced_AP"),
                                      ("source_balanced_AUROC", "source_balanced_AUROC"),
                                      ("AP_forgetting", "F_AP"), ("Fmean", "Fmean"), ("Fws", "Fws")]:
                near(point[metric], row["dev_" + published], "development endpoint " + published, "selection")
    expected = read_csv(base, "selection/decisions.csv")
    check(len(expected) == 60, "expected both rules for 30 problems", "selection")
    conditions = sorted({row["condition"] for row in expected})
    endpoints = {row["run_id"]: row for row in read_csv(base, "selection/order_initialization_endpoints.csv") if row["split"] == "test"}
    replayed = []
    for condition in conditions:
        for seed in (2027, 2028, 2029):
            members = [r for r in candidates if condition in r["candidate_sets"] and r["seed"] == seed]
            check(bool(members), f"empty candidate set: {condition}/{seed}", "selection")
            for rule, criterion in (("A", "max_mAP"), ("C", "constrained")):
                chosen = select(members, criterion)
                match = [r for r in expected if r["condition"] == condition and int(r["seed"]) == seed and r["rule"] == rule]
                check(len(match) == 1, "missing/duplicate reference decision", "selection")
                reference = match[0]
                check(chosen["status"] == reference["status"] and (chosen["config_key"] or "") == reference["configuration"],
                      f"decision mismatch: {condition}/{seed}/{rule}", "selection")
                result = dict(condition=condition, seed=seed, rule=rule, **chosen)
                if chosen["status"] == "SELECTED":
                    candidate = next(r for r in members if r["config_key"] == chosen["config_key"])
                    if "Pool 20" in candidate["candidate_sets"]:
                        test = pool[candidate["config_key"], seed, "test"]
                    else:
                        original = endpoints[candidate["run_id"]]
                        test = {name: float(original[old]) for name, old in (("mAP", "mAP"), ("Fws", "Fws"), ("F_AP", "F"))}
                    result.update(test_mAP=test["mAP"], test_Fws=test["Fws"], test_F_AP=test["F_AP"])
                    for field in ("dev_mAP", "dev_Fws", "test_mAP", "test_Fws"):
                        near(result[field], reference[field], "selected " + field, "selection")
                replayed.append(result)
    problems = []
    for condition in conditions:
        for seed in (2027, 2028, 2029):
            a, c = [next(r for r in replayed if r["condition"] == condition and r["seed"] == seed and r["rule"] == rule) for rule in ("A", "C")]
            row = dict(condition=condition, seed=seed, avg_pick=a["config_key"], avg_F=100*a["test_F_AP"],
                       avg_Fws=100*a["test_Fws"], avg_mAP=100*a["test_mAP"], cons_status=c["status"], cons_pick=c["config_key"])
            if c["status"] == "SELECTED":
                row.update(cons_Fws=100*c["test_Fws"], cons_mAP=100*c["test_mAP"],
                           dFws=100*(a["test_Fws"]-c["test_Fws"]), cost=100*(a["test_mAP"]-c["test_mAP"]), same=a["config_key"] == c["config_key"])
            problems.append(row)
    for expected_row in read_csv(base, "selection/problems.csv"):
        row = next(r for r in problems if r["condition"] == expected_row["condition"] and r["seed"] == int(expected_row["seed"]))
        for field in ("avg_F", "avg_Fws", "avg_mAP", "cons_Fws", "cons_mAP", "dFws", "cost"):
            if expected_row[field]:
                near(row[field], expected_row[field], "30-problem " + field, "selection")
    feasible = [r for r in problems if r["cons_status"] == "SELECTED"]
    summary = dict(n=len(problems), avg_gt5=sum(r["avg_Fws"] > 5 for r in problems), feasible=len(feasible),
                   cons_gt5=sum(r["cons_Fws"] > 5 for r in feasible), same=sum(r["same"] for r in feasible),
                   dFws_mean=mean(r["dFws"] for r in feasible), cost_mean=mean(r["cost"] for r in feasible),
                   cost_median=median(r["cost"] for r in feasible), cost_max=max(r["cost"] for r in feasible),
                   avgF_min=min(r["avg_F"] for r in problems), avgF_max=max(r["avg_F"] for r in problems),
                   avgFws_min=min(r["avg_Fws"] for r in problems), avgFws_max=max(r["avg_Fws"] for r in problems))
    for field, value in json.loads((base / "selection/expected_summary.json").read_text()).items():
        near(summary[field], value, "headline " + field, "selection")
    # All seven criteria, including equal-source AP, use development rows only.
    criteria = []
    reference = json.loads((base / "selection/expected_criteria.json").read_text())
    for size in (14, 20):
        for criterion in OBJECTIVES:
            rows = []
            for seed in (2027, 2028, 2029):
                members = [r for r in candidates if f"Pool {size}" in r["candidate_sets"] and r["seed"] == seed]
                check(len(members) == size, "wrong pool membership", "criteria")
                selected = select(members, criterion)
                check(selected["status"] == "SELECTED", "unexpected criterion status", "criteria")
                point = pool[selected["config_key"], seed, "test"]
                rows.append(dict(pool=size, seed=seed, criterion=criterion, **selected,
                                 test_Fws_pp=100*point["Fws"], test_mAP_pct=100*point["mAP"]))
            criteria.extend(rows)
            label = "balanced_AP" if criterion == "max_source_balanced_AP" else criterion
            old = reference[f"{size}_{label}"]
            check([r["config_key"] for r in rows] == old["keys"], "criterion identities", "criteria")
            near(sum(r["test_Fws_pp"] > 5 for r in rows), old["n5"], "criterion count above 5 pp", "criteria")
            for field, name in (("test_Fws_pp", "fws"), ("test_mAP_pct", "mAP")):
                near(mean(r[field] for r in rows), old[name][0], "criterion mean", "criteria")
                near(stdev(r[field] for r in rows), old[name][1], "criterion sample SD", "criteria")
    return replayed, problems, criteria, summary


def confusion(row, prefix, positives, negatives):
    tp, fp, tn, fn = [int(row[prefix + name + "_n"]) for name in ("TP", "FP", "TN", "FN")]
    check(min(tp, fp, tn, fn) >= 0 and tp+fn == positives and tn+fp == negatives, "confusion support mismatch", "thresholds")
    return dict(sensitivity=tp/positives, specificity=tn/negatives, flagged_share=(tp+fp)/(positives+negatives),
                flagged_n=tp+fp, TP_n=tp, FP_n=fp, TN_n=tn, FN_n=fn)


def replay_thresholds(base):
    cxr = read_csv(base, "thresholds/CXR_arms.csv")
    index, derived = {}, {}
    for row in cxr:
        key = row["pool"], row["seed"], row["arm"]
        check(key not in index, "duplicate CXR arm", "thresholds")
        index[key] = row
        derived[key] = confusion(row, "", int(row["positive_n"]), int(row["negative_n"]))
        for metric in ("sensitivity", "specificity", "flagged_share", "flagged_n"):
            near(derived[key][metric], row[metric], "CXR count-derived " + metric, "thresholds")
    for key, row in index.items():
        base_row = index[key[0], key[1], "T0_F"]
        positive = int(row["positive_n"])
        near(int(row["TP_n"]) - int(base_row["TP_n"]), int(row["gained_n"]) - int(row["lost_n"]), "CXR net/lost/gained identity", "thresholds")
        near(int(row["lost_n"])/positive, row["lost_share"], "CXR lost denominator", "thresholds")
        near((int(row["gained_n"]) - int(row["lost_n"]))/positive, row["net_sensitivity_change"], "CXR net sensitivity", "thresholds")
    contrasts = []
    saved = read_csv(base, "thresholds/CXR_contrasts.csv")
    for pool in ("14", "20"):
        for seed in ("2027", "2028", "2029"):
            values = {}
            for policy in ("F", "U"):
                a, c = [index[pool, seed, rule + "_" + policy] for rule in ("A", "C")]
                av, cv = [derived[pool, seed, rule + "_" + policy] for rule in ("A", "C")]
                n = int(a["positive_n"])
                values[policy] = dict(lost_A_minus_C_n=int(a["lost_n"])-int(c["lost_n"]),
                                      lost_A_minus_C_pp=100*(int(a["lost_n"])-int(c["lost_n"]))/n,
                                      **{met + "_C_minus_A_pp": 100*(cv[met]-av[met]) for met in ("sensitivity", "specificity", "flagged_share")})
            values["U-F"] = {field: values["U"][field]-values["F"][field] for field in values["F"]}
            for policy, measures in values.items():
                reference = next(r for r in saved if (r["pool"], r["seed"], r["policy"]) == (pool, seed, policy))
                for field, value in measures.items():
                    near(value, reference[field], "CXR paired " + field, "thresholds")
                contrasts.append(dict(pool=pool, seed=seed, policy=policy, **measures))
    for row in read_csv(base, "thresholds/CXR_seed_summary.csv"):
        values = [r[row["metric"]] for r in contrasts if (r["pool"], r["policy"]) == (row["pool"], row["policy"])]
        near(mean(values), row["mean"], "CXR three-seed mean", "thresholds")
        near(stdev(values), row["sample_SD"], "CXR three-seed sample SD", "thresholds")
    for row in read_csv(base, "thresholds/CXR_paired_intervals.csv"):
        reference = next(r for r in contrasts if (r["pool"], r["seed"], r["policy"]) == (row["pool"], row["seed"], row["policy"]))
        near(reference[row["metric"]+"_pp"], row["estimate_pp"], "CXR CI point estimate", "stored_intervals")
        check(int(row["valid_repeats_n"])+int(row["invalid_repeats_n"]) == int(row["repeats_n"]), "CXR interval draw count", "stored_intervals")
    ct, ct_values = {}, {}
    for row in read_csv(base, "thresholds/CT_workpoints.csv"):
        key = tuple(row[k] for k in ("key", "seed", "disease", "point", "condition"))
        check(key not in ct, "duplicate CT workpoint", "thresholds")
        ct[key] = row
        first, final = [confusion(row, stage+"_", int(row["positive_n"]), int(row["negative_n"])) for stage in ("first", "T3")]
        ct_values[key] = final
        for metric in ("sensitivity", "specificity", "flagged_share", "flagged_n"):
            near(first[metric], row["first_"+metric], "CT first " + metric, "thresholds")
            near(final[metric], row["T3_"+metric], "CT final " + metric, "thresholds")
        near(final["TP_n"]-first["TP_n"], int(row["gained_n"])-int(row["lost_n"]), "CT net/lost/gained identity", "thresholds")
        for metric in ("sensitivity", "specificity", "flagged_share"):
            near(100*(final[metric]-first[metric]), row["T3_minus_first_"+metric+"_pp"], "CT drift " + metric, "thresholds")
    differences = []
    for row in read_csv(base, "thresholds/CT_policy_differences.csv"):
        key = tuple(row[k] for k in ("key", "seed", "disease", "point"))
        fixed, updated = ct_values[key+("F",)], ct_values[key+("U",)]
        for field in ("first_threshold", "first_TP_n", "first_FP_n", "first_TN_n", "first_FN_n"):
            near(ct[key+("F",)][field], ct[key+("U",)][field], "CT policy preserves " + field, "thresholds")
        result = dict(zip(("key", "seed", "disease", "point"), key))
        for metric in ("sensitivity", "specificity", "flagged_share"):
            result[metric+"_pp"] = 100*(updated[metric]-fixed[metric])
            near(result[metric+"_pp"], row[metric+"_pp"], "CT policy difference " + metric, "thresholds")
        differences.append(result)
    for row in read_csv(base, "thresholds/CT_paired_intervals.csv"):
        key = tuple(row[k] for k in ("key", "seed", "disease", "point"))
        value = next(r[row["metric"]+"_pp"] for r in differences if tuple(r[k] for k in ("key", "seed", "disease", "point")) == key)
        near(value, row["estimate_pp"], "CT CI point estimate", "stored_intervals")
        check(int(row["valid_repeats_n"])+int(row["invalid_repeats_n"]) == int(row["repeats_n"]), "CT interval draw count", "stored_intervals")
    return contrasts, differences


def replay_pretrained(base):
    runs = defaultdict(list)
    for row in read_csv(base, "benchmarks/pretrained_cells.csv"):
        near(float(row["final_AUROC"])-float(row["first_AUROC"]), row["delta_AUROC"], "pretrained AUROC change", "pretrained")
        near(float(row["final_AP"])-float(row["first_AP"]), row["delta_AP"], "pretrained AP change", "pretrained")
        check(row["has_retention_window"] == "True", "unexpected missing retention window", "pretrained")
        runs[row["protocol"], row["method"], int(row["seed"])].append(row)
    expected = json.loads((base / "benchmarks/pretrained.json").read_text())
    output, methods = [], defaultdict(list)
    for (protocol, method, seed), rows in sorted(runs.items()):
        check(len(rows) == 4, "pretrained run needs four monitored cells", "pretrained")
        losses = [100*(float(r["first_AUROC"])-float(r["final_AUROC"])) for r in rows]
        result = dict(protocol=protocol, method=method, seed=seed, Fws_pp=max(losses), Fmean_pp=mean(losses))
        methods[protocol+"_"+method].append(result)
        output.append(result)
    for key, rows in methods.items():
        for field, original in (("Fws_pp", "Fws"), ("Fmean_pp", "Fmean")):
            near(mean(r[field] for r in rows), expected[key][original][0], "pretrained mean", "pretrained")
            near(stdev(r[field] for r in rows), expected[key][original][1], "pretrained sample SD", "pretrained")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--output", type=Path, required=True, help="new output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("output must be a new directory")
    version = verify_manifest(args.results)
    decisions, problems, criteria, headline = replay_selection(args.results)
    cxr, ct = replay_thresholds(args.results)
    pretrained = replay_pretrained(args.results)
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in (("decisions", decisions), ("selection_problems", problems), ("selection_criteria", criteria),
                       ("CXR_policy_contrasts", cxr), ("CT_policy_differences", ct), ("pretrained_retention", pretrained)):
        write_csv(args.output / (name+".csv"), rows)
    report = dict(status="PASS", paper_version=version, checks=dict(CHECKS), total_checks=sum(CHECKS.values()),
                  selection_summary=headline,
                  scope="Recomputed decisions, stage/cell aggregation, selected test consequences and confusion-count arithmetic from released aggregate measurements.",
                  not_recomputed=["training or image inference", "patient-level AP/AUROC", "internal threshold fitting from predictions", "patient bootstrap CI bounds"])
    (args.output / "verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")
    print(f"PASS: {sum(CHECKS.values())} checks; {len(problems)} selection problems; {len(criteria)} criterion/seed choices")
    print(f"Average-choice test loss >5 pp: {headline['avg_gt5']}/30; feasible constrained: {headline['feasible']}/30; constrained >5 pp: {headline['cons_gt5']}/26")
    print(f"Mean reduction {headline['dFws_mean']:.2f} pp; mean mAP cost {headline['cost_mean']:.2f} pp")
    print(args.output)


if __name__ == "__main__":
    main()
