"""One job per GPU: two processes on one 8 GB card ran it out of memory and killed both (2026-11-22).
Each GPU has its own lock file next to the model cache (shared by every container through the
volume). A job takes the first free GPU, or waits until one frees up."""
import fcntl
import os
import sys
import time
from contextlib import contextmanager
from pathlib import Path


def lock_dir() -> Path:
    d = os.environ.get("TRAWSGRIFIO_LOCK_DIR") or os.environ.get("HF_HOME") or Path.home() / ".cache"
    return Path(d)


@contextmanager
def claim_gpu(count: int, only: int | None = None, poll: float = 5.0):
    """Yield the index of a free GPU while holding its lock. `only` pins one GPU."""
    indexes = [only] if only is not None else list(range(max(count, 1)))
    d = lock_dir()
    d.mkdir(parents=True, exist_ok=True)
    files = {i: open(d / f".gpu{i}.lock", "w") for i in indexes}
    try:
        waiting = False
        while True:
            for i, f in files.items():
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue
                try:
                    yield i
                finally:
                    fcntl.flock(f, fcntl.LOCK_UN)
                return
            if not waiting:
                print(f"waiting for a free GPU ({len(indexes)} busy)", file=sys.stderr, flush=True)
                waiting = True
            time.sleep(poll)
    finally:
        for f in files.values():
            f.close()


@contextmanager
def no_gpu():
    yield 0
