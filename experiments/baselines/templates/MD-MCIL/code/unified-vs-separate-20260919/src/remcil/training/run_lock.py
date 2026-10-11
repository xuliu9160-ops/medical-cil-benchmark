"""Linux run-directory exclusion, including orphaned training children.

Locks are keyed by the resolved output directory, in a sibling .run_locks/
folder so admission never mistakes a lock for an unprovenanced experiment.
Close descriptors rather than explicitly unlocking: a child may inherit the
same open-file description and must retain its lock if the queue exits.
"""
from __future__ import annotations
import fcntl
import functools
import hashlib
import json
import os
import threading
from pathlib import Path

LOCK_FD_ENV = 'MDMCIL_RUN_LOCK_FD'


class RunBusyError(RuntimeError):
    pass


def lock_path(root):
    root = Path(root).resolve()
    return root.parent / '.run_locks' / (hashlib.sha256(str(root).encode()).hexdigest() + '.lock')


def _option(args, name):
    for i, value in enumerate(args):
        if value == name:
            return args[i+1] if i+1 < len(args) else None
        if value.startswith(name+'='):
            return value.split('=', 1)[1]
    return None


def process_identity(pid, proc_root=Path('/proc')):
    path = Path(proc_root) / str(pid)
    try:
        fields = (path/'stat').read_text().rsplit(') ', 1)[1].split()
        if fields[0] in {'Z', 'X'}:
            return None
        return {'pid': int(pid), 'ppid': int(fields[1]), 'start_ticks': int(fields[19])}
    except (FileNotFoundError, ProcessLookupError):
        return None


def live_cli_runs(root, *, proc_root=Path('/proc'), exclude_pid=None):
    """Resolve CLI plan/output overrides; prune forked loader descendants.

    PID alone or a stale launch JSON is never evidence of a live run. This is
    a same-host compatibility check for older children that lack the lock.
    """
    root = Path(root).resolve(); found = []
    for proc in Path(proc_root).iterdir():
        if not proc.name.isdigit():
            continue
        try:
            args = [s for s in (proc/'cmdline').read_bytes().decode().split('\0') if s]
        except (FileNotFoundError, ProcessLookupError, PermissionError):
            continue
        if not any(a == '-m' and args[i+1:i+2] == ['remcil.cli.run'] for i, a in enumerate(args)):
            continue
        explicit_id = _option(args, '--run-id')
        if explicit_id is not None and explicit_id != root.name:
            continue
        try:
            identity = process_identity(proc.name, proc_root)
            if identity is None:
                continue
            cwd = (proc/'cwd').resolve(strict=True)
            plan_arg = _option(args, '--plan')
            if plan_arg is None:
                raise RunBusyError('cannot identify training process without --plan')
            plan_path = Path(plan_arg)
            if not plan_path.is_absolute():
                plan_path = cwd/plan_path
            config = json.loads(plan_path.read_text())['run']
            run_id = explicit_id or config['run_id']
            output = Path(_option(args, '--output-dir') or config['output_dir'])
            if not output.is_absolute():
                output = cwd/output
            if (output/run_id).resolve() != root:
                continue
            env = (proc/'environ').read_bytes().split(b'\0')
            visible = next((x.split(b'=', 1)[1].decode() for x in env if x.startswith(b'CUDA_VISIBLE_DEVICES=')), None)
            identity.update(run_root=str(root), gpu=int(visible) if visible and visible.isdigit() else None)
            found.append(identity)
        except (FileNotFoundError, ProcessLookupError):
            # Exiting processes disappear between procfs reads. An extant,
            # ambiguous matching process must not be silently ignored.
            if proc.exists():
                raise RunBusyError(f'cannot resolve live training PID {proc.name}')
        except (PermissionError, KeyError, ValueError) as error:
            raise RunBusyError(f'cannot identify training PID {proc.name}: {error}') from error
    by_pid = {p['pid']: p for p in found}
    def has_matching_ancestor(p):
        parent = p['ppid']; visited = set()
        while parent > 1 and parent not in visited:
            if parent in by_pid:
                return True
            visited.add(parent)
            info = process_identity(parent, proc_root)
            if info is None:
                break
            parent = info['ppid']
        return False
    return [p for p in found if not has_matching_ancestor(p) and p['pid'] != exclude_pid]


def lock_is_busy(root):
    path = lock_path(root)
    if not path.exists():
        return False
    with path.open('a+') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


class RunDirectoryLock:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.fd = None
        self._depth = 0
        self._thread_lock = threading.RLock()

    def __enter__(self):
        self._thread_lock.acquire()
        try:
            if not self._depth:
                path = lock_path(self.root); path.parent.mkdir(parents=True, exist_ok=True)
                inherited = os.environ.get(LOCK_FD_ENV)
                self.fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
                if inherited is not None:
                    try:
                        parent_fd = int(inherited)
                        a, b = os.fstat(parent_fd), os.fstat(self.fd)
                        if (a.st_dev, a.st_ino) == (b.st_dev, b.st_ino):
                            duplicate = os.dup(parent_fd)
                            os.close(self.fd); self.fd = duplicate
                    except (ValueError, OSError):
                        pass
                try:
                    fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError as error:
                    raise RunBusyError(f'run directory already locked: {self.root}') from error
                owners = live_cli_runs(self.root, exclude_pid=os.getpid())
                if owners:
                    raise RunBusyError(f'run already active: {self.root}; owners={owners}')
                owner = process_identity(os.getpid()) or {'pid': os.getpid()}
                owner.update(run_root=str(self.root), hostname=os.uname().nodename)
                os.ftruncate(self.fd, 0); os.lseek(self.fd, 0, os.SEEK_SET); os.write(self.fd, json.dumps(owner).encode()); os.fsync(self.fd)
            self._depth += 1
            return self
        except BaseException:
            if self.fd is not None and not self._depth:
                os.close(self.fd); self.fd = None
            self._thread_lock.release()
            raise

    def __exit__(self, *exc):
        self._depth -= 1
        if not self._depth and self.fd is not None:
            os.close(self.fd); self.fd = None
        self._thread_lock.release()


def exclusive_run(function):
    """Protect admission/status/checkpoints, including direct run_stage calls."""
    @functools.wraps(function)
    def wrapped(self, *args, **kwargs):
        if not hasattr(self, '_directory_lock'):
            self._directory_lock = RunDirectoryLock(self.layout.root)
        with self._directory_lock:
            return function(self, *args, **kwargs)
    return wrapped
