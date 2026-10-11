#!/usr/bin/env python3
"""Build the authoritative CT-RATE file manifest for a pinned HuggingFace revision.

Lists every file under the requested prefixes and records, per file, the size and the
LFS ``sha256`` that HuggingFace itself publishes. That sha256 is the reference the
downloader and the integrity auditor both verify against, so it is fetched once, from
the pinned revision, and stored as provenance.

The tree endpoint is readable without credentials even though the file bytes are gated,
so this runs before any token is available.

Output is JSON Lines, one record per file, sorted by path for byte-stable output:

    {"path": ..., "size": ..., "sha256": ..., "blob_oid": ...}
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from huggingface_hub import HfApi
from huggingface_hub.utils import HfHubHTTPError

REPO = "ibrahimhamamci/CT-RATE"
REVISION = "deeca4d89e9f978d4d1bccd88a55071ddbb146bb"


def collect(
    api: HfApi, repo: str, revision: str, prefix: str
) -> list[dict[str, object]]:
    """Return one record per file under ``prefix``, skipping directories."""
    out: list[dict[str, object]] = []
    n_no_lfs = 0
    for entry in api.list_repo_tree(
        repo_id=repo,
        revision=revision,
        path_in_repo=prefix,
        recursive=True,
        repo_type="dataset",
    ):
        # Directories have no size/lfs attributes; only files carry the sha256 we need.
        if not hasattr(entry, "size"):
            continue
        lfs = getattr(entry, "lfs", None)
        sha = getattr(lfs, "sha256", None) if lfs is not None else None
        if sha is None:
            # Small non-LFS files are stored as plain git blobs and have no sha256 here.
            n_no_lfs += 1
        out.append(
            {
                "path": entry.path,
                "size": entry.size,
                "sha256": sha,
                "blob_oid": getattr(entry, "blob_id", None),
            }
        )
    if n_no_lfs:
        print(
            f"  note: {n_no_lfs} file(s) under {prefix} are not LFS (no sha256)",
            file=sys.stderr,
        )
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--out", required=True, help="output .jsonl path")
    p.add_argument("--repo", default=REPO)
    p.add_argument("--revision", default=REVISION)
    p.add_argument(
        "--prefix",
        action="append",
        default=None,
        help="repo path prefix to list; repeatable (default: dataset/valid_fixed, dataset/train_fixed)",
    )
    args = p.parse_args(argv)
    prefixes = args.prefix or ["dataset/valid_fixed", "dataset/train_fixed"]

    api = HfApi()
    records: list[dict[str, object]] = []
    for prefix in prefixes:
        print(f"listing {prefix} ...", file=sys.stderr)
        try:
            got = collect(api, args.repo, args.revision, prefix)
        except HfHubHTTPError as exc:
            print(f"FAILED to list {prefix}: {exc}", file=sys.stderr)
            return 2
        print(f"  {len(got)} files", file=sys.stderr)
        records.extend(got)

    records.sort(key=lambda r: r["path"])
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, sort_keys=True) + "\n")
    tmp.replace(out)  # atomic rename

    total = sum(int(r["size"]) for r in records)
    missing_sha = sum(1 for r in records if not r["sha256"])
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    summary = {
        "repo": args.repo,
        "revision": args.revision,
        "prefixes": prefixes,
        "files": len(records),
        "total_bytes": total,
        "total_TB_decimal": round(total / 1e12, 4),
        "files_without_sha256": missing_sha,
        "manifest_sha256": digest,
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
