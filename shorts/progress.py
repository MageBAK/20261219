"""Readable progress for local runs and GitHub Actions."""
from contextlib import contextmanager
import threading
import time

_LOCK = threading.Lock()


def log(message):
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    parts = str(message).split(" | ")
    if len(parts) > 1:
        level, detail = parts[0], " · ".join(parts[1:])
        level = {"WARNING": "WARN", "RUNNING": "WORKING"}.get(level, level)
        message = f"{level:<8} {detail}"
    with _LOCK:
        print(f"[{stamp} UTC] {message}", flush=True)


@contextmanager
def stage(name):
    start = time.monotonic()
    log(f"START | {name}")
    try:
        yield
    except Exception as exc:
        log(f"WARNING | {name} | {type(exc).__name__}")
        raise
    else:
        log(f"DONE | {name} | {time.monotonic()-start:.1f}s")


@contextmanager
def activity(name, interval=30):
    """Show progress during blocking model and encoder calls."""
    start = time.monotonic()
    stopped = threading.Event()

    def heartbeat():
        while not stopped.wait(interval):
            log(f"RUNNING | {name} | {time.monotonic()-start:.0f}s")

    log(f"START | {name}")
    worker = threading.Thread(target=heartbeat, daemon=True)
    worker.start()
    try:
        yield
    except Exception as exc:
        log(f"WARNING | {name} | {type(exc).__name__}")
        raise
    else:
        log(f"DONE | {name} | {time.monotonic()-start:.1f}s")
    finally:
        stopped.set()
        worker.join()
