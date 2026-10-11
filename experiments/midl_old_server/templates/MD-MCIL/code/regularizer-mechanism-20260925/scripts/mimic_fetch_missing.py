"""Fetch MIMIC-CXR-JPG files that are on record but missing on disk, and verify
present files against the release's own SHA256SUMS.txt.

Two modes, one checksum source:

  --verify   hash files that are already present and compare against
             SHA256SUMS.txt.  Answers "is what we have actually correct?", which
             is a different question from "is it present by name?".
  (default)  download the paths listed in --missing-list, verify each against
             SHA256SUMS.txt, and place it atomically.

Contract, from the brief:

  * Raw data is read-only (section 3 law 6).  This script **never** overwrites and
    **never** moves an existing file: if the final path exists, the file is
    skipped, no matter what.  It only fills holes.
  * A single file's failure never aborts the batch; failures go to their own log
    (section 6).
  * Temp file plus atomic rename; a partial download is never visible at the final
    path.
  * Resumable: an already-verified file is skipped on the next run.
  * Credentials come from the environment or a netrc-style file and are never
    written to stdout, the status file or the failure log (section 11).

PhysioNet's mimic-cxr-jpg is credentialed access: set PHYSIONET_USER and
PHYSIONET_PASSWORD, or pass --netrc pointing at a file with a
`machine physionet.org login <u> password <p>` line.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, Optional, Tuple

BASE = "https://physionet.org/files/mimic-cxr-jpg/2.1.0"
CHUNK = 4 << 20


class Credentials:
    """A username/password pair that refuses to be printed."""

    __slots__ = ("_user", "_password")

    def __init__(self, user: str, password: str) -> None:
        self._user = user
        self._password = password

    @property
    def pair(self) -> Tuple[str, str]:
        return (self._user, self._password)

    def __repr__(self) -> str:  # pragma: no cover - defensive
        return "<Credentials redacted>"

    __str__ = __repr__


def load_credentials(netrc_path: Optional[Path]) -> Credentials:
    user = os.environ.get("PHYSIONET_USER")
    password = os.environ.get("PHYSIONET_PASSWORD")
    if user and password:
        return Credentials(user, password)
    if netrc_path is not None:
        import netrc

        auth = netrc.netrc(str(netrc_path)).authenticators("physionet.org")
        if auth and auth[0] and auth[2]:
            return Credentials(auth[0], auth[2])
    print(
        "no PhysioNet credentials: set PHYSIONET_USER and PHYSIONET_PASSWORD, "
        "or pass --netrc <file> with a physionet.org entry.  "
        "mimic-cxr-jpg is credentialed access and returns HTTP 403 without them.",
        file=sys.stderr,
    )
    # exit 3 == "a credential is missing or rejected", same convention as
    # scripts/ctrate_download.py, so a wrapper can tell it from a data error.
    raise SystemExit(3)


def load_checksums(path: Path, wanted: Optional[set] = None) -> Dict[str, str]:
    """Parse `<sha256>  <relative path>` lines, optionally filtered."""
    out: Dict[str, str] = {}
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.rstrip("\n")
            if not line:
                continue
            digest, _, rel = line.partition(" ")
            rel = rel.strip()
            if len(digest) != 64 or not rel:
                continue
            if wanted is not None and rel not in wanted:
                continue
            out[rel] = digest
    return out


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


def read_list(path: Path) -> list:
    return [ln.strip() for ln in path.read_text().splitlines() if ln.strip()]


# ---------------------------------------------------------------------------
# verify mode
# ---------------------------------------------------------------------------
def verify(root: Path, sums: Dict[str, str], out: Path, limit: Optional[int]) -> int:
    tally = {"checked": 0, "ok": 0, "mismatch": 0, "absent": 0}
    bad: list = []
    items: Iterable[Tuple[str, str]] = sorted(sums.items())
    started = time.time()
    for rel, want in items:
        if limit is not None and tally["checked"] >= limit:
            break
        target = root / rel
        tally["checked"] += 1
        if not target.exists():
            tally["absent"] += 1
            continue
        if sha256_file(target) == want:
            tally["ok"] += 1
        else:
            tally["mismatch"] += 1
            bad.append(rel)
        if tally["checked"] % 5000 == 0:
            rate = tally["checked"] / max(time.time() - started, 1e-9)
            print(
                f"[verify] {tally['checked']}/{len(sums)} "
                f"ok={tally['ok']} mismatch={tally['mismatch']} "
                f"absent={tally['absent']} {rate:.1f} files/s",
                flush=True,
            )
    report = {
        "mode": "verify",
        "root": str(root),
        "elapsed_seconds": round(time.time() - started, 3),
        **tally,
        "mismatched_count": len(bad),
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    tmp.replace(out)
    # The mismatched paths are restricted identifiers, so they go to a sibling
    # file that is never committed, not into the JSON report.
    if bad:
        side = out.with_name(out.stem + "_mismatched_paths.txt")
        side.write_text("\n".join(bad) + "\n")
        print(f"[verify] {len(bad)} mismatched paths written to {side}", flush=True)
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if tally["mismatch"] == 0 else 1


# ---------------------------------------------------------------------------
# fetch mode
# ---------------------------------------------------------------------------
def fetch_one(
    rel: str,
    want_sha: str,
    root: Path,
    creds: Credentials,
    attempts: int,
    failure_log: Path,
) -> str:
    """Return one of 'skipped', 'fetched', 'failed'.  Never raises."""
    import requests

    final = root / rel
    if final.exists():
        # Raw data is read-only.  Present means done, full stop.
        return "skipped"

    final.parent.mkdir(parents=True, exist_ok=True)
    part = final.with_suffix(final.suffix + ".part")
    url = f"{BASE}/{rel}"
    last_err: Optional[Exception] = None
    used = 0

    for attempt in range(1, attempts + 1):
        used = attempt
        try:
            if part.exists():
                part.unlink()
            with requests.get(
                url, auth=creds.pair, stream=True, timeout=(30, 300)
            ) as resp:
                if resp.status_code in (401, 403):
                    raise PermissionError(
                        f"HTTP {resp.status_code}: credentials missing or lack "
                        "access to mimic-cxr-jpg"
                    )
                if resp.status_code == 404:
                    raise FileNotFoundError("HTTP 404: not present at the release URL")
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for block in resp.iter_content(CHUNK):
                        if block:
                            fh.write(block)

            digest = sha256_file(part)
            if digest != want_sha:
                part.unlink()
                raise OSError("sha256 mismatch against SHA256SUMS.txt (discarded)")

            if final.exists():
                # Lost a race with something else; the existing file wins.
                part.unlink()
                return "skipped"
            part.replace(final)
            return "fetched"

        except Exception as exc:  # one file must never abort the batch
            last_err = exc
            if part.exists():
                try:
                    part.unlink()
                except OSError:
                    pass
            if isinstance(exc, PermissionError):
                break  # retrying will not fix authorization
            if attempt < attempts:
                time.sleep(min(60, 2**attempt) + random.uniform(0, 2))

    with open(failure_log, "a", encoding="utf-8") as fh:
        fh.write(
            json.dumps(
                {
                    "path": rel,
                    "attempts_used": used,
                    "attempts_configured": attempts,
                    "error_class": type(last_err).__name__,
                    "error": str(last_err),
                },
                sort_keys=True,
            )
            + "\n"
        )
    if isinstance(last_err, PermissionError):
        raise SystemExit(3) from last_err
    return "failed"


def fetch(
    root: Path,
    missing: list,
    sums: Dict[str, str],
    creds: Optional[Credentials],
    attempts: int,
    failure_log: Path,
    status_file: Path,
    dry_run: bool,
) -> int:
    unlisted = [r for r in missing if r not in sums]
    if unlisted:
        raise SystemExit(
            f"{len(unlisted)} requested paths are absent from SHA256SUMS.txt; "
            "refusing to fetch a file we cannot verify"
        )

    already = [r for r in missing if (root / r).exists()]
    todo = [r for r in missing if r not in set(already)]
    print(
        f"requested={len(missing)} already_present={len(already)} to_fetch={len(todo)}",
        flush=True,
    )
    if dry_run or creds is None:
        print("dry run: nothing fetched")
        return 0

    tally = {"skipped": len(already), "fetched": 0, "failed": 0}
    started = time.time()
    for i, rel in enumerate(todo, 1):
        result = fetch_one(rel, sums[rel], root, creds, attempts, failure_log)
        tally[result] += 1
        status = {
            "mode": "fetch",
            "requested": len(missing),
            "to_fetch": len(todo),
            "processed": i,
            **tally,
            "elapsed_seconds": round(time.time() - started, 3),
        }
        tmp = status_file.with_suffix(status_file.suffix + ".tmp")
        tmp.write_text(json.dumps(status, indent=2, sort_keys=True) + "\n")
        tmp.replace(status_file)
        print(f"[{i}/{len(todo)}] {result}", flush=True)

    print(json.dumps(tally, indent=2, sort_keys=True))
    return 0 if tally["failed"] == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True, help="the 2.1.0 directory")
    ap.add_argument("--sha256sums", type=Path, default=None)
    ap.add_argument("--missing-list", type=Path, default=None)
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--status-file", type=Path, default=Path("mimic_fetch_status.json"))
    ap.add_argument(
        "--failure-log", type=Path, default=Path("mimic_fetch_failures.jsonl")
    )
    ap.add_argument("--netrc", type=Path, default=None)
    ap.add_argument("--attempts", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sums_path = args.sha256sums or (args.root / "SHA256SUMS.txt")
    if not sums_path.exists():
        raise SystemExit(f"checksum file not found: {sums_path}")

    if args.verify:
        sums = load_checksums(sums_path)
        print(f"loaded {len(sums)} checksums", flush=True)
        return verify(args.root, sums, args.status_file, args.limit)

    if args.missing_list is None:
        raise SystemExit("--missing-list is required unless --verify is given")
    missing = read_list(args.missing_list)
    sums = load_checksums(sums_path, wanted=set(missing))
    print(
        f"loaded {len(sums)} checksums for {len(missing)} requested paths", flush=True
    )

    # A dry run reports what would be fetched and touches no network, so it
    # must not demand credentials the caller does not need yet.
    creds = None if args.dry_run else load_credentials(args.netrc)
    args.failure_log.parent.mkdir(parents=True, exist_ok=True)
    args.status_file.parent.mkdir(parents=True, exist_ok=True)
    return fetch(
        args.root,
        missing,
        sums,
        creds,
        args.attempts,
        args.failure_log,
        args.status_file,
        args.dry_run,
    )


if __name__ == "__main__":
    sys.exit(main())
