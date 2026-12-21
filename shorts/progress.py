"""Readable progress for local runs and GitHub Actions."""
from contextlib import contextmanager
import threading
import time
import json
from pathlib import Path

_LOCK = threading.Lock()


def audit(kind, **details):
    """Record model inputs and outputs in the workflow artifact."""
    record = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "kind": kind, **details}
    try:
        with _LOCK:
            path = Path("output/prompt_audit.jsonl")
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        log("WARN | prompt audit unavailable")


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
def activity(name, interval=120):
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

@contextmanager
def timed(name):
    """Record elapsed wall time for a named operation, including failures."""
    start = time.monotonic()
    try:
        yield
    finally:
        audit("timing", name=name, seconds=round(time.monotonic() - start, 3))
