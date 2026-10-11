#!/usr/bin/env python3
"""Append one event to the MD-MCIL append-only experiment registry.

Implements the recording contract in MD-MCIL_MASTER_BRIEF.md section 8.1. The registry
is JSON Lines and is *only ever appended to*: this script refuses to rewrite or
truncate an existing file, and writes each record as a single line terminated by a
newline so that a partially written line can be detected downstream.

Fields the codebase can already provide are read from the codebase rather than
recomputed: ``protocol_hash`` comes from ``ProtocolSpec.protocol_sha256`` and
``architecture_sha256`` from ``remcil.models.architecture_sha256``.

Usage
-----
    python scripts/registry_append.py --registry PATH --run-id ID --event-type planned \
        --purpose "..." [--method vanilla] [--protocol configs/protocols/md_mcil_v0.1.json] \
        [--set key=value ...] [--set-json key=<json> ...]
"""

from __future__ import annotations

import argparse
import getpass
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

EVENT_TYPES = ("planned", "start", "resume", "complete", "failed", "aborted", "blocked")


def _run(cmd: list[str], cwd: str | None = None) -> str | None:
    """Return stripped stdout of ``cmd``, or None if it cannot be run."""
    try:
        out = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, check=False)
    except OSError:
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip()


def git_state(repo: Path) -> dict[str, object]:
    """Collect the git provenance fields required by section 8.1."""
    r = str(repo)
    status = _run(["git", "status", "--short"], cwd=r)
    diff = _run(["git", "diff", "HEAD"], cwd=r) or ""
    return {
        "code_repository": r,
        "git_branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=r),
        "git_commit": _run(["git", "rev-parse", "HEAD"], cwd=r),
        "git_describe": _run(["git", "describe", "--tags", "--always"], cwd=r),
        "git_dirty": bool(status),
        "git_status_short": status,
        "git_diff_hash": hashlib.sha256(diff.encode()).hexdigest(),
    }


def hardware_state() -> dict[str, object]:
    """Collect host, CPU, RAM and GPU identity without importing torch."""
    query = "index,name,uuid,memory.total,driver_version,compute_cap"
    smi = _run(["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader"])
    gpus: list[dict[str, str]] = []
    if smi:
        for line in smi.splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) == 6:
                gpus.append(
                    {
                        "index": parts[0],
                        "name": parts[1],
                        "uuid": parts[2],
                        "memory_total": parts[3],
                        "driver_version": parts[4],
                        "compute_cap": parts[5],
                    }
                )
    mem_kb = None
    try:
        for line in open("/proc/meminfo"):
            if line.startswith("MemTotal"):
                mem_kb = int(line.split()[1])
                break
    except OSError:
        pass
    cpu_model = None
    try:
        for line in open("/proc/cpuinfo"):
            if line.startswith("model name"):
                cpu_model = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {
        "hostname": socket.gethostname(),
        "user": getpass.getuser(),
        "CPU": cpu_model,
        "logical_cpus": os.cpu_count(),
        "RAM_GiB": round(mem_kb / 2**20, 1) if mem_kb else None,
        "GPU_count": len(gpus),
        "GPU_name": [g["name"] for g in gpus],
        "GPU_UUID": [g["uuid"] for g in gpus],
        "driver_version": gpus[0]["driver_version"] if gpus else None,
        "OS": platform.platform(),
    }


def software_state() -> dict[str, object]:
    """Collect interpreter and torch/CUDA versions, tolerating a missing torch."""
    state: dict[str, object] = {
        "Python_version": platform.python_version(),
        "python_executable": sys.executable,
        "PyTorch_version": None,
        "CUDA_version": None,
        "cuDNN_version": None,
        "cuda_is_available": None,
    }
    try:
        import torch
    except ImportError:
        return state
    state["PyTorch_version"] = torch.__version__
    state["CUDA_version"] = torch.version.cuda
    state["cuDNN_version"] = torch.backends.cudnn.version()
    state["cuda_is_available"] = torch.cuda.is_available()
    return state


def sha256_file(path: str | os.PathLike[str]) -> str | None:
    """Stream a file into sha256; None if it cannot be read."""
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def _parse_pairs(pairs: list[str], as_json: bool) -> dict[str, object]:
    out: dict[str, object] = {}
    for item in pairs:
        if "=" not in item:
            raise SystemExit(f"--set/--set-json expects key=value, got {item!r}")
        key, raw = item.split("=", 1)
        out[key] = json.loads(raw) if as_json else raw
    return out


def build_record(args: argparse.Namespace) -> dict[str, object]:
    repo = Path(args.repo).resolve()
    record: dict[str, object] = {
        "run_id": args.run_id,
        "event_type": args.event_type,
        "parent_run_id": args.parent_run_id,
        "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "purpose": args.purpose,
        "formal_or_pilot": args.formal_or_pilot,
        "method": args.method,
        "stage": args.stage,
        "working_directory": str(Path.cwd()),
        "exact_command": args.exact_command,
        "config_path": args.config_path,
        "random_seed": args.random_seed,
        "notes": args.notes,
    }
    record.update(hardware_state())
    record.update(software_state())
    record.update(git_state(repo))

    if args.protocol:
        protocol_path = Path(args.protocol)
        if not protocol_path.is_absolute():
            protocol_path = repo / protocol_path
        # Take the hash from the codebase rather than recomputing it (section 8.1).
        sys.path.insert(0, str(repo / "src"))
        from remcil.protocol import load_protocol_spec

        spec = load_protocol_spec(str(protocol_path))
        record["protocol_id"] = spec.protocol_id
        record["protocol_version"] = spec.protocol_version
        record["protocol_hash"] = spec.protocol_sha256
        record["config_path"] = record["config_path"] or str(protocol_path)

    if args.pip_freeze:
        record["pip_freeze_hash"] = sha256_file(args.pip_freeze)
        record["pip_freeze_path"] = args.pip_freeze

    record.update(_parse_pairs(args.set, as_json=False))
    record.update(_parse_pairs(args.set_json, as_json=True))
    return record


def append_record(registry: Path, record: dict[str, object]) -> None:
    """Append one JSON line, creating the registry if it does not exist yet."""
    registry.parent.mkdir(parents=True, exist_ok=True)
    if registry.exists():
        # An append-only file must end with a newline before we add to it.
        with open(registry, "rb") as fh:
            if (
                fh.seek(0, os.SEEK_END)
                and (fh.seek(-1, os.SEEK_END), fh.read(1))[1] != b"\n"
            ):
                raise SystemExit(
                    f"{registry} does not end with a newline; refusing to append to a "
                    "possibly truncated registry. Inspect the last line by hand."
                )
    line = json.dumps(record, ensure_ascii=False, sort_keys=True)
    if "\n" in line:
        raise SystemExit("record serialised to more than one line; refusing to write")
    with open(registry, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--registry", required=True)
    p.add_argument("--run-id", required=True)
    p.add_argument("--event-type", required=True, choices=EVENT_TYPES)
    p.add_argument("--purpose", required=True)
    p.add_argument("--repo", default=str(Path(__file__).resolve().parent.parent))
    p.add_argument("--parent-run-id", default=None)
    p.add_argument(
        "--formal-or-pilot",
        default=None,
        choices=[None, "formal", "pilot", "smoke", "audit"],
    )
    p.add_argument("--method", default=None)
    p.add_argument("--stage", default=None)
    p.add_argument(
        "--protocol",
        default=None,
        help="protocol JSON; hash is taken from ProtocolSpec",
    )
    p.add_argument("--pip-freeze", default=None, help="pip freeze file to hash")
    p.add_argument("--exact-command", default=None)
    p.add_argument("--config-path", default=None)
    p.add_argument("--random-seed", type=int, default=None)
    p.add_argument("--notes", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--set-json", action="append", default=[], metavar="KEY=JSON")
    args = p.parse_args(argv)

    record = build_record(args)
    append_record(Path(args.registry), record)
    print(json.dumps(record, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
