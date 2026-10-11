"""Run identity and append-only events; all methods share this implementation."""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path

import torch
from remcil.protocol import canonical_json_bytes, sha256_hex


def git_state():
    root = Path(__file__).resolve().parents[3]
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], stderr=subprocess.DEVNULL)
    try:
        return {"repository": str(root), "commit": git("rev-parse", "HEAD").decode().strip(),
                "branch": git("branch", "--show-current").decode().strip(),
                "dirty": bool(git("status", "--porcelain")),
                "tracked_diff_sha256": hashlib.sha256(git("diff", "HEAD", "--binary")).hexdigest()}
    except (OSError, subprocess.CalledProcessError):
        return {"repository": str(root), "commit": None, "dirty": True}


def run_identity(spec, config, method, data):
    payload = {"run_id": config.run_id, "run_tier": config.run_tier,
               "protocol_sha256": spec.protocol_sha256,
               "common_config_sha256": config.config_sha256,
               "method": method.name,
               "method_hyperparameters": method.describe().get("hyperparameters", {}),
               "data_config": data, "git": git_state()}
    payload["identity_sha256"] = sha256_hex(canonical_json_bytes(payload))
    return payload


def check_identity(previous, current):
    for key in ("run_id", "run_tier", "protocol_sha256", "common_config_sha256", "method", "method_hyperparameters", "data_config", "git"):
        if previous.get(key) != current.get(key):
            raise ValueError(f"run identity mismatch in {key}; allocate a new run ID")


def validate_freeze(path, identity):
    if not path:
        raise ValueError("formal run requires a release_freeze file")
    frozen = json.loads(Path(path).read_text())
    if identity["git"]["dirty"] or not identity["git"]["commit"]:
        raise ValueError("formal code must have a clean, identifiable Git commit")
    expected = {"git_commit": identity["git"]["commit"],
                "protocol_sha256": identity["protocol_sha256"],
                "common_config_sha256": identity["common_config_sha256"]}
    for key, value in expected.items():
        if frozen.get(key) != value:
            raise ValueError(f"release freeze mismatch: {key}")
    method = identity["method"]
    if frozen.get("method_hyperparameters", {}).get(method) != identity["method_hyperparameters"]:
        raise ValueError("method hyperparameters do not match the release freeze")
    if frozen.get("readiness") != "GO" or not frozen.get("budget_approval"):
        raise ValueError("release has no GO and recorded budget approval")
    if frozen.get("data_config") != identity["data_config"]:
        raise ValueError("data config does not match release freeze")
    expected_device = frozen.get("execution", {}).get("cuda_visible_devices")
    if expected_device is not None and os.environ.get("CUDA_VISIBLE_DEVICES") != expected_device:
        raise ValueError("CUDA_VISIBLE_DEVICES differs from the frozen execution GPU")
    allowed_devices = frozen.get("execution", {}).get("allowed_cuda_visible_devices")
    if allowed_devices is not None and os.environ.get("CUDA_VISIBLE_DEVICES") not in allowed_devices:
        raise ValueError("CUDA_VISIBLE_DEVICES is not in the frozen execution GPU set")
    return frozen


def append_event(path, event):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(), **event}
    data = (json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n").encode()
    import fcntl
    with path.open("ab", buffering=0) as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        handle.write(data)
        os.fsync(handle.fileno())
        fcntl.flock(handle, fcntl.LOCK_UN)


def environment():
    return {"python": sys.version, "pytorch": torch.__version__, "cuda": torch.version.cuda,
            "cudnn": torch.backends.cudnn.version(), "hostname": platform.node(),
            "CUDA_VISIBLE_DEVICES": os.environ.get("CUDA_VISIBLE_DEVICES"),
            "command": shlex.join([arg.decode() for arg in Path("/proc/self/cmdline").read_bytes().split(b"\0") if arg]), "cwd": os.getcwd(),
            "pid": os.getpid(),
            "amp": False, "pretrained_weights": None, "initialization": "scratch",
            "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "CUBLAS_WORKSPACE_CONFIG": os.environ.get("CUBLAS_WORKSPACE_CONFIG")}
