"""One GPU job at a time: a second process ran the 8 GB card out of memory and killed both
(2026-11-22). The lock file lives in the shared models volume, so it holds across containers."""
import fcntl
import os
import sys
from contextlib import contextmanager
from pathlib import Path


def lock_path() -> Path:
    base = os.environ.get("TRAWSGRIFIO_LOCK") or os.path.join(os.environ.get("HF_HOME", Path.home() / ".cache"), ".gpu.lock")
    return Path(base)


@contextmanager
def gpu_lock(enabled: bool = True):
    if not enabled:
        yield
        return
    p = lock_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            print(f"waiting for the GPU (another job holds {p})", file=sys.stderr, flush=True)
            fcntl.flock(f, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)
