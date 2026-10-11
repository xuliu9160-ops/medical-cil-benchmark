#!/usr/bin/env python3
"""Resumable, checksum-verifying downloader for a pinned CT-RATE revision.

Requirements this implements (MD-MCIL section 3 engineering rules plus the user's
2026-09-06 instructions for the Option-A re-download):

* **Per-file sha256 verification.** Every file is verified against the sha256 that
  HuggingFace publishes for it, taken from the manifest built by
  ``ctrate_build_manifest.py``. A file whose digest does not match is never accepted.
* **Idempotent / skip-if-correct.** A file already on disk with the right size *and*
  the right sha256 is skipped without re-reading it from the network. ``--assume-size-ok``
  skips the local re-hash for speed once a prior full audit has passed.
* **Resumable.** Partial downloads land in ``<name>.part`` and are continued with an
  HTTP Range request. A verified file is moved into place with an atomic rename, so an
  interrupted run never leaves a half-written file at the final path.
* **One bad file does not stop the batch.** Every per-file error is caught, counted,
  appended to a failure log, and the run continues to the next file.
* **Separate failure log.** ``--failure-log`` receives one JSON line per failure with
  the path, attempt count, error class and message.
* **Progress reporting.** A JSON status file is rewritten periodically with
  files/bytes done, measured MB/s and an ETA, so progress can be read without
  attaching to the process.

The gated repository requires a token: pass ``--token-file`` (a file containing only
the token) or set ``HF_TOKEN``. The token is never written to the status file, the
failure log, or stdout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

CHUNK = 8 << 20  # 8 MiB: large enough that NFS write latency is amortised
RESOLVE = "https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"


def utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path: Path, chunk: int = CHUNK) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def read_token(token_file: str | None) -> str | None:
    if token_file:
        tok = Path(token_file).read_text().strip()
        return tok or None
    return (
        os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN") or None
    )


class Progress:
    """Periodically rewritten JSON status file; also prints a one-line heartbeat."""

    def __init__(
        self,
        path: Path,
        total_files: int,
        total_bytes: int,
        already_bytes: int,
        every: float = 20.0,
    ):
        self.path = path
        self.total_files = total_files
        self.total_bytes = total_bytes
        self.already_bytes = already_bytes
        self.every = every
        self.t0 = time.monotonic()
        self.last = 0.0
        self.done_files = 0
        self.skipped_files = 0
        self.failed_files = 0
        self.downloaded_bytes = 0
        self.current = None

    def maybe_write(self, force: bool = False) -> None:
        now = time.monotonic()
        if not force and now - self.last < self.every:
            return
        self.last = now
        elapsed = max(now - self.t0, 1e-6)
        rate = self.downloaded_bytes / elapsed
        remaining = max(
            self.total_bytes - self.already_bytes - self.downloaded_bytes, 0
        )
        eta_s = remaining / rate if rate > 0 else None
        payload = {
            "updated_utc": utc(),
            "elapsed_s": round(elapsed, 1),
            "files_total": self.total_files,
            "files_completed_this_run": self.done_files,
            "files_skipped_already_verified": self.skipped_files,
            "files_failed": self.failed_files,
            "bytes_total_target": self.total_bytes,
            "bytes_already_present_at_start": self.already_bytes,
            "bytes_downloaded_this_run": self.downloaded_bytes,
            "bytes_remaining": remaining,
            "pct_complete": round(
                100.0
                * (self.already_bytes + self.downloaded_bytes)
                / max(self.total_bytes, 1),
                3,
            ),
            "measured_MB_s": round(rate / 1e6, 2),
            "eta_hours": round(eta_s / 3600, 2) if eta_s is not None else None,
            "current_file": self.current,
        }
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2))
        tmp.replace(self.path)
        print(
            f"[{payload['updated_utc']}] {payload['pct_complete']:.2f}% "
            f"({(self.already_bytes + self.downloaded_bytes) / 1e12:.3f}/{self.total_bytes / 1e12:.3f} TB) "
            f"{payload['measured_MB_s']:.1f} MB/s  ETA {payload['eta_hours']} h  "
            f"ok={self.done_files} skip={self.skipped_files} fail={self.failed_files}",
            flush=True,
        )


def log_failure(log_path: Path, record: dict[str, object]) -> None:
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, sort_keys=True) + "\n")


def download_one(
    session: requests.Session,
    repo: str,
    rev: str,
    rec: dict[str, object],
    dest_root: Path,
    prog: Progress,
    attempts: int,
    failure_log: Path,
) -> tuple[str, int]:
    """Fetch one file. Returns (status, bytes_downloaded). Never raises."""
    rel = str(rec["path"])
    want_sha = rec["sha256"]
    want_size = int(rec["size"])
    final = dest_root / rel
    part = final.with_name(final.name + ".part")
    final.parent.mkdir(parents=True, exist_ok=True)

    url = RESOLVE.format(repo=repo, rev=rev, path=rel)
    last_err: Exception | None = None
    used = 0

    for attempt in range(1, attempts + 1):
        used = attempt
        try:
            have = part.stat().st_size if part.exists() else 0
            if have > want_size:
                # A longer-than-expected part file cannot be a valid prefix; restart it.
                part.unlink()
                have = 0
            headers = {"Range": f"bytes={have}-"} if have else {}
            with session.get(
                url, headers=headers, stream=True, timeout=(30, 300)
            ) as resp:
                if resp.status_code in (401, 403):
                    raise PermissionError(
                        f"HTTP {resp.status_code}: token missing or lacks gated access"
                    )
                if have and resp.status_code == 200:
                    # Server ignored the Range request; start over rather than corrupt.
                    have = 0
                    mode = "wb"
                elif have and resp.status_code == 206:
                    mode = "ab"
                else:
                    resp.raise_for_status()
                    mode = "wb"
                    have = 0
                if resp.status_code not in (200, 206):
                    resp.raise_for_status()
                got = 0
                with open(part, mode) as fh:
                    for block in resp.iter_content(CHUNK):
                        if not block:
                            continue
                        fh.write(block)
                        got += len(block)
                        prog.downloaded_bytes += len(block)
                        prog.maybe_write()

            actual_size = part.stat().st_size
            if actual_size != want_size:
                raise OSError(
                    f"size mismatch after download: got {actual_size}, want {want_size}"
                )
            digest = sha256_file(part)
            if want_sha and digest != want_sha:
                part.unlink()  # a wrong digest is never kept
                raise OSError("sha256 mismatch (file discarded, will retry)")
            part.replace(final)  # atomic rename into final position
            return "ok", got

        except Exception as exc:  # one file must never abort the batch
            last_err = exc
            if isinstance(exc, PermissionError):
                break  # auth failure will not fix itself by retrying
            if attempt < attempts:
                time.sleep(min(60, 2**attempt) + random.uniform(0, 2))

    log_failure(
        failure_log,
        {
            "timestamp_utc": utc(),
            "path": rel,
            "expected_size": want_size,
            "attempts_used": used,
            "attempts_configured": attempts,
            "error_class": type(last_err).__name__,
            "error": str(last_err)[:500],
        },
    )
    return ("auth_failed" if isinstance(last_err, PermissionError) else "failed"), 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--manifest", required=True, help="jsonl from ctrate_build_manifest.py"
    )
    p.add_argument(
        "--dest-root",
        required=True,
        help="root that repo-relative paths are joined onto",
    )
    p.add_argument("--status-file", required=True)
    p.add_argument("--failure-log", required=True)
    p.add_argument("--repo", default="ibrahimhamamci/CT-RATE")
    p.add_argument("--revision", default="deeca4d89e9f978d4d1bccd88a55071ddbb146bb")
    p.add_argument("--token-file", default=None)
    p.add_argument("--attempts", type=int, default=4)
    p.add_argument(
        "--limit", type=int, default=None, help="stop after N files (smoke testing)"
    )
    p.add_argument(
        "--assume-size-ok",
        action="store_true",
        help="treat an existing file of exactly the right size as verified, skipping the local re-hash",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would happen, download nothing",
    )
    args = p.parse_args(argv)

    records = [json.loads(line) for line in open(args.manifest, encoding="utf-8")]
    if args.limit:
        records = records[: args.limit]
    dest_root = Path(args.dest_root)
    total_bytes = sum(int(r["size"]) for r in records)

    # Classify what is already on disk before starting, so progress is meaningful.
    present_ok = 0
    already_bytes = 0
    todo: list[dict[str, object]] = []
    print(
        f"auditing {len(records)} manifest entries against {dest_root} ...", flush=True
    )
    for rec in records:
        f = dest_root / str(rec["path"])
        if f.exists() and f.stat().st_size == int(rec["size"]):
            if args.assume_size_ok or sha256_file(f) == rec["sha256"]:
                present_ok += 1
                already_bytes += int(rec["size"])
                continue
        todo.append(rec)
    print(
        f"  already verified : {present_ok} files, {already_bytes / 1e12:.4f} TB\n"
        f"  to download      : {len(todo)} files, {(total_bytes - already_bytes) / 1e12:.4f} TB",
        flush=True,
    )

    if args.dry_run:
        print(
            json.dumps(
                {
                    "present_ok": present_ok,
                    "todo": len(todo),
                    "todo_bytes": total_bytes - already_bytes,
                },
                indent=2,
            )
        )
        return 0
    if not todo:
        print("nothing to do; all manifest files present and verified")
        return 0

    token = read_token(args.token_file)
    if not token:
        print(
            "ERROR: no token. CT-RATE is gated and file bytes return HTTP 401 without one.\n"
            "Provide --token-file PATH or export HF_TOKEN.",
            file=sys.stderr,
        )
        return 3

    session = requests.Session()
    session.headers["Authorization"] = f"Bearer {token}"
    session.headers["User-Agent"] = "MD-MCIL/ctrate_download"

    prog = Progress(Path(args.status_file), len(records), total_bytes, already_bytes)
    failure_log = Path(args.failure_log)
    failure_log.parent.mkdir(parents=True, exist_ok=True)
    prog.skipped_files = present_ok
    prog.maybe_write(force=True)

    for rec in todo:
        prog.current = str(rec["path"])
        status, _ = download_one(
            session,
            args.repo,
            args.revision,
            rec,
            dest_root,
            prog,
            args.attempts,
            failure_log,
        )
        if status == "ok":
            prog.done_files += 1
        else:
            prog.failed_files += 1
            if status == "auth_failed":
                prog.maybe_write(force=True)
                print(
                    "ERROR: authentication failed; stopping (not a per-file problem).",
                    file=sys.stderr,
                )
                return 3
        prog.maybe_write()

    prog.current = None
    prog.maybe_write(force=True)
    print(
        f"done: ok={prog.done_files} skipped={prog.skipped_files} failed={prog.failed_files}"
    )
    return 1 if prog.failed_files else 0


if __name__ == "__main__":
    raise SystemExit(main())
