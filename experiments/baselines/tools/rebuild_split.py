#!/usr/bin/env python3
"""Rebuild and verify frozen membership, labels, masks and exclusions."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import re
from pathlib import Path


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def read_recipe(path):
    path = Path(path)
    with gzip.open(path, "rt") as handle:
        header = json.loads(next(handle))
        members = [json.loads(line) for line in handle]
    profiles = json.loads(path.with_name(path.name.replace(".jsonl.gz", ".profiles.json")).read_text())
    if len({key for key, _ in members}) != len(members):
        raise ValueError("Duplicate member in frozen recipe")
    return header, members, profiles


def member_key(row, fields):
    return hashlib.sha256(json.dumps([row.get(key, "") for key in fields], ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def labels_digest(rows):
    return hashlib.sha256("".join(hashlib.sha256(row["global_target_vector"].encode()).hexdigest() for row in rows).encode()).hexdigest()


def validate_rows(rows, header, members, profiles, *, require_cache=False):
    """Validate meaning independently of Parquet serialization and cache paths.

    Every row, including exclusions, must retain its original position. The
    fixed profiles cover stages, label masks, inclusion and QC classifications.
    Pixel bytes are checked during preparation and by the runtime loader.
    """
    if len(rows) != len(members):
        raise ValueError("Frozen row count differs")
    width = len(header["target_class_names"])
    for index, (row, (expected_key, profile)) in enumerate(zip(rows, members)):
        if member_key(row, header["key_fields"]) != expected_key:
            raise ValueError(f"Frozen member/order differs at row {index}")
        target = row.get("global_target_vector", "")
        if not isinstance(target, str) or len(target) != width or set(target) - {"0", "1"}:
            raise ValueError(f"Invalid target vector at row {index}")
        for column, expected in profiles[profile].items():
            if row.get(column) != expected:
                raise ValueError(f"Frozen {column} differs at row {index}")
        if require_cache and not row["exclusion_reason"]:
            if not row.get("processed_path") or not re.fullmatch(r"[0-9a-f]{64}", row.get("processed_checksum", "")):
                raise ValueError(f"Included row {index} has no bound pixel cache")
    if labels_digest(rows) != header["ordered_labels_digest"]:
        raise ValueError("Frozen ordered labels differ")
    return {"rows": len(rows), "included": sum(not row["exclusion_reason"] for row in rows),
            "ordered_labels_digest": header["ordered_labels_digest"],
            "membership_order_masks_exclusions": "verified"}


def verify_manifest(path, recipe, *, expected_original_sha=None, require_cache=True):
    import pyarrow.parquet as pq
    header, members, profiles = read_recipe(recipe)
    if expected_original_sha is not None and header["source_file_sha256"] != expected_original_sha:
        raise ValueError("Recipe is not for the required original manifest")
    table = pq.read_table(path)
    if table.column_names != header["columns"]:
        raise ValueError("Manifest columns/order differ from frozen schema")
    report = validate_rows(table.to_pylist(), header, members, profiles, require_cache=require_cache)
    report.update(sha256=sha256(path), original_sha256=header["source_file_sha256"],
                  recipe_sha256=sha256(recipe),
                  profiles_sha256=sha256(Path(recipe).with_name(Path(recipe).name.replace(".jsonl.gz", ".profiles.json"))),
                  mode="reconstructed")
    return report


def recipe_for_manifest(recipe_root, relative_manifest):
    relative = Path(relative_manifest)
    if relative.is_absolute() or ".." in relative.parts or len(relative.parts) != 3 or relative.parts[1] != "manifests":
        raise ValueError("Expected release/manifests/name.parquet")
    return Path(recipe_root) / relative.parts[0] / (relative.stem + ".jsonl.gz")


def rebuild(recipe, candidates, source_classes, output):
    import pyarrow as pa
    import pyarrow.parquet as pq
    output = Path(output)
    if output.exists():
        raise FileExistsError("Refusing to overwrite a manifest")
    header, members, profiles = read_recipe(recipe)
    permutation = [source_classes.index(name) for name in header["target_class_names"]]
    needed = {key for key, _ in members}
    found = {}
    for path in candidates:
        path = Path(path)
        for candidate in sorted(path.glob("*.parquet")) if path.is_dir() else [path]:
            for row in pq.read_table(candidate).to_pylist():
                key = member_key(row, header["key_fields"])
                if key not in needed:
                    continue
                labels = "".join(row["global_target_vector"][i] for i in permutation)
                if key in found and found[key]["global_target_vector"] != labels:
                    raise ValueError("Conflicting label versions for " + key)
                if key in found and found[key].get("processed_checksum") != row.get("processed_checksum"):
                    raise ValueError("Conflicting pixel-cache versions for " + key)
                found[key] = dict(row, global_target_vector=labels)
    rows = []
    for key, profile in members:
        if key not in found:
            raise ValueError("Missing candidate " + key + "; do not randomize or impute")
        row = dict(found[key], **profiles[profile])
        rows.append({column: row.get(column, "") for column in header["columns"]})
    report = validate_rows(rows, header, members, profiles)
    output.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pylist(rows), output)
    report.update(output=str(output), sha256=sha256(output), original_sha256=header["source_file_sha256"],
                  parquet_byte_identity="not claimed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recipe", type=Path, required=True)
    parser.add_argument("--candidates", type=Path, nargs="+", required=True)
    parser.add_argument("--source-protocol", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(rebuild(args.recipe, args.candidates,
                             json.loads(args.source_protocol.read_text())["global_classes"], args.output), indent=2))


if __name__ == "__main__":
    main()
