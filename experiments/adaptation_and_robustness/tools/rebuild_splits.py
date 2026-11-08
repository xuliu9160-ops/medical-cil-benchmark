"""Apply frozen transformations to original or verified reconstructed manifests."""
import argparse
import gzip
import hashlib
import importlib.util
import json
import shutil
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_verifier(recipe_root):
    path = recipe_root.parent / "tools/rebuild_split.py"
    spec = importlib.util.spec_from_file_location("frozen_split_verifier", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--only", help="Exact recipe output path for a bounded check")
    parser.add_argument("--input-mode", choices=("original", "reconstructed"), default="original")
    parser.add_argument("--baseline-recipes", type=Path,
                        default=Path(__file__).resolve().parents[2] / "baselines/splits")
    args = parser.parse_args()
    import pandas as pd
    package = Path(__file__).resolve().parents[1]
    with gzip.open(package / "splits/frozen_recipes.json.gz", "rt") as handle:
        recipes = json.load(handle)
    if args.only:
        recipes = [recipe for recipe in recipes if recipe["output"] == args.only]
        if not recipes:
            parser.error("--only does not name a frozen output")
    verifier = load_verifier(args.baseline_recipes) if args.input_mode == "reconstructed" else None
    checked = {}
    # Check every input before creating any derived output.
    for recipe in recipes:
        source = args.inputs / recipe["input"]
        destination = args.work / recipe["output"]
        if destination.exists():
            raise FileExistsError(f"Refusing overwrite: {destination}")
        if recipe["input"] in checked:
            continue
        if verifier:
            frozen = verifier.recipe_for_manifest(args.baseline_recipes, recipe["input"])
            checked[recipe["input"]] = verifier.verify_manifest(
                source, frozen, expected_original_sha=recipe["input_sha256"])
        else:
            digest = sha(source)
            if digest != recipe["input_sha256"]:
                raise ValueError(f"Wrong original input: {source}; use reconstructed mode only for verified frozen membership")
            checked[recipe["input"]] = {"sha256": digest, "mode": "original"}
    report = []
    for recipe in recipes:
        source = args.inputs / recipe["input"]
        destination = args.work / recipe["output"]
        frame = pd.read_parquet(source)
        if len(frame) != recipe["rows"]:
            raise ValueError("Frozen input row count differs")
        frame["global_target_vector"] = frame.global_target_vector.map(
            lambda value: "".join(value[i] for i in recipe["target_permutation"]))
        for column, rule in recipe["overrides"].items():
            frame[column] = rule["constant"] if "constant" in rule else rule["values"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        if recipe["input_sha256"] == recipe["original_output_sha256"]:
            shutil.copyfile(source, destination)
        else:
            frame.to_parquet(destination, index=False)
        digest = sha(destination)
        report.append({"path": recipe["output"], "sha256": digest,
                       "historical_bytes_equal": digest == recipe["original_output_sha256"]})
    for protocol in args.work.glob("*/protocols/*/protocol.json"):
        data = json.loads(protocol.read_text())
        manifests = protocol.parent / "manifests"
        expected = data["data_binding"]["manifest_sha256"]
        if not manifests.exists() or not all((manifests / (name + ".parquet")).exists() for name in expected):
            continue
        for name in expected:
            expected[name] = sha(manifests / (name + ".parquet"))
        protocol.write_text(json.dumps(data, indent=2) + "\n")
    destination = args.work / "validation/protocols/D/protocol.json"
    if destination.exists():
        shutil.copyfile(args.work / "new_methods/protocols/ordinary4/protocol.json", destination)
    args.work.mkdir(parents=True, exist_ok=True)
    (args.work / "split_rebuild.json").write_text(json.dumps({
        "no_resampling": True, "input_mode": args.input_mode, "inputs": checked, "files": report}, indent=2) + "\n")
    print(f"Rebuilt {len(report)} manifests with {args.input_mode} input verification; no pixels read")


if __name__ == "__main__":
    main()
