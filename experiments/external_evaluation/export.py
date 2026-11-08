"""Bind frozen internal choices/thresholds to new external inference outputs."""
import json
from pathlib import Path

import numpy as np

from inference import CLASSES, MONITORED, digest, require


def read_index(path, profile):
    path = Path(path).resolve()
    index = json.loads(path.read_text())
    require(index.get("schema_version") == 1 and index.get("source") in ("cxr", "ct"), "invalid inference index")
    require(index.get("cohort_profile") == profile, "external output profile mismatch")
    require(index.get("classes") == CLASSES, "inference class-order mismatch")
    cohort_path = path.parent / index["cohort_arrays"]["path"]
    require(cohort_path.resolve().is_relative_to(path.parent), "cohort array path escapes inference output")
    require(digest(cohort_path) == index["cohort_arrays"]["sha256"], "cohort arrays changed")
    with np.load(cohort_path, allow_pickle=False) as data:
        cohort = {k: data[k] for k in data.files}
    require(set(cohort) == {"sample_ids", "patient_ids", "targets", "valid_mask"}, "unexpected cohort array fields")
    require(len(np.unique(cohort["sample_ids"])) == len(cohort["sample_ids"]), "duplicate cohort samples")
    require(cohort["targets"].shape == cohort["valid_mask"].shape == (len(cohort["sample_ids"]), len(CLASSES)), "cohort shape mismatch")
    return path, index, cohort


def trajectory(index_path, index, cohort, run_id):
    run = index["runs"][run_id]
    stages = {}
    for stage in run["stages"]:
        target = (index_path.parent / stage["path"]).resolve()
        require(target.is_relative_to(index_path.parent) and digest(target) == stage["sha256"], "stage predictions missing/changed")
        with np.load(target, allow_pickle=False) as data:
            require(str(data["stage"]) == stage["stage"] and str(data["run_id"]) == run_id, "stage/run array identity mismatch")
            require(data["classes"].tolist() == CLASSES, "stage class order mismatch")
            p = data["probabilities"]
            seen = data["seen_mask"]
            require(p.shape == cohort["targets"].shape and seen.shape == (len(CLASSES),), "stage prediction shape mismatch")
            require(np.isfinite(p[:, seen]).all() and ((p[:, seen] >= 0) & (p[:, seen] <= 1)).all(), "invalid stage probabilities")
            require(np.isnan(p[:, ~seen]).all(), "unseen head columns must be undefined")
            require([d for d, s in zip(CLASSES, seen) if s] == stage["seen_classes"], "stage scope mismatch")
            stages[stage["stage"]] = p.copy()
    require(len(stages) == len(run["stages"]), "duplicate trajectory stages")
    final = stages[run["stages"][-1]["stage"]]
    require(np.isfinite(final).all(), "final checkpoint must predict all five external classes")
    first = np.full_like(final, np.nan)
    for disease, stage in run["anchors"].items():
        require(disease in MONITORED and stage in stages, "invalid monitored anchor")
        column = CLASSES.index(disease)
        require(np.isfinite(stages[stage][:, column]).all(), "missing first-legal-stage predictions")
        first[:, column] = stages[stage][:, column]
    require(set(run["anchors"]) == set(MONITORED), "both monitored findings required")
    return first, final


def export(indices, selection_path, thresholds_path, output, criterion="sensitivity90", profile="paper"):
    """Create NPZ/config for paired analysis; no decisions or thresholds are fitted."""
    selection_path, thresholds_path, output = Path(selection_path).resolve(), Path(thresholds_path).resolve(), Path(output).resolve()
    require(not output.exists(), "export output must be new")
    require(criterion in ("sensitivity90", "youden"), "unknown threshold criterion")
    require(profile in ("paper", "synthetic"), "invalid cohort profile")
    selection = json.loads(selection_path.read_text())
    thresholds = json.loads(thresholds_path.read_text())
    require(selection.get("schema_version") == 1 and selection.get("partition") == "internal_development", "choices must be frozen on internal development")
    require(thresholds.get("partition") == "internal_development" and thresholds.get("external_labels_used") is False,
            "thresholds must be frozen internal-development fits")
    require(selection.get("pairs"), "no feasible frozen pairs")
    pairs = selection["pairs"]
    require(all(set(p) == {"pool", "seed", "A", "C"} for p in pairs), "pairs require pool, seed, A and C run IDs")
    require(len({(p["pool"], p["seed"]) for p in pairs}) == len(pairs), "duplicate frozen pool/seed")
    run_ids = sorted({p[rule] for p in pairs for rule in ("A", "C")})
    aliases = {run: f"r{i:03d}" for i, run in enumerate(run_ids)}
    loaded = [read_index(path, profile) for path in indices]
    sources = [index["source"] for _, index, _ in loaded]
    require(sources and len(set(sources)) == len(sources), "duplicate/empty source indices")
    config = dict(sources={}, pairs=[], policy_comparisons=[])
    for pair in pairs:
        for policy in ("F", "U"):
            config["pairs"].append(dict(pool=pair["pool"], seed=pair["seed"], policy=policy,
                                        A=aliases[pair["A"]]+"_"+policy, C=aliases[pair["C"]]+"_"+policy))
        config["policy_comparisons"].append(dict(pool=pair["pool"], seed=pair["seed"], fixed="F", updated="U"))
    payloads = {}
    for index_path, index, cohort in loaded:
        source = index["source"]
        require(index["catalog_sha256"] == selection["catalog_sha256"], "inference catalog differs from development choice lock")
        require(set(run_ids) <= set(index["runs"]), "inference is missing a selected trajectory")
        arrays = dict(cohort)
        runs = {}
        for run_id in run_ids:
            run = index["runs"][run_id]
            require(all(p["seed"] == run["seed"] for p in pairs if run_id in (p["A"], p["C"])), "selected run/seed mismatch")
            metadata = thresholds["run_metadata"][run_id]
            expected_hashes = {s["stage"]: s["checkpoint_sha256"] for s in run["stages"]}
            require(metadata["catalog_stage_hashes"] == expected_hashes and metadata["protocol_sha256"] == run["protocol_sha256"] and metadata["seed"] == run["seed"],
                    "threshold fits belong to a different checkpoint trajectory/protocol/seed")
            fitted = thresholds["sources"][source][run_id]
            require(fitted["seed"] == run["seed"] and fitted["anchors"] == run["anchors"], "threshold first-stage identity mismatch")
            values = fitted["criteria"][criterion]
            for key in ("first_thresholds", "final_thresholds"):
                require(set(values[key]) == set(MONITORED) and all(isinstance(v, (int, float)) and np.isfinite(v) for v in values[key].values()), "undefined/missing fitted threshold")
            first, final = trajectory(index_path, index, cohort, run_id)
            alias = aliases[run_id]
            arrays[alias+"_first"], arrays[alias+"_final"] = first, final
            for policy in ("F", "U"):
                runs[alias+"_"+policy] = dict(seed=run["seed"], first=alias+"_first", final=alias+"_final", anchors=run["anchors"],
                                              first_thresholds=values["first_thresholds"],
                                              final_thresholds=values["first_thresholds"] if policy == "F" else values["final_thresholds"])
        payloads[source] = arrays
        config["sources"][source] = dict(npz=source+".npz", classes=CLASSES, monitored=MONITORED,
                                          label_views={"main": dict(targets="targets", valid_mask="valid_mask")},
                                          bootstrap=dict(seed=271828 if source == "cxr" else 6406114, mode="multinomial" if source == "cxr" else "integers"), runs=runs)
    if set(sources) == {"cxr", "ct"}:
        config["combined_views"] = {"primary": {"cxr": "main", "ct": "main"}}
    output.mkdir(parents=True)
    files = {}
    for source, arrays in payloads.items():
        np.savez_compressed(output / (source+".npz"), **arrays)
        files[source+".npz"] = digest(output / (source+".npz"))
    (output / "analysis.json").write_text(json.dumps(config, indent=2, allow_nan=False)+"\n")
    files["analysis.json"] = digest(output / "analysis.json")
    identity = dict(schema_version=1, cohort_profile=profile, criterion=criterion, selection_sha256=digest(selection_path),
                    thresholds_sha256=digest(thresholds_path), inputs={index["source"]: digest(path) for path, index, _ in loaded},
                    run_aliases=aliases, outputs=files, fits_recomputed=False, selection_recomputed=False)
    (output / "export_identity.json").write_text(json.dumps(identity, indent=2)+"\n")
    return config
