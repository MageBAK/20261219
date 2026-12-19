"""Readable, immediate progress for local runs and GitHub Actions."""
from contextlib import contextmanager
import os
import time


def log(message):
    stamp = time.strftime("%H:%M:%S", time.gmtime())
    print(f"[{stamp} UTC] {message}", flush=True)


@contextmanager
def stage(name):
    start = time.monotonic()
    actions = os.environ.get("GITHUB_ACTIONS") == "true"
    if actions:
        print(f"::group::{name}", flush=True)
    log(f"START | {name}")
    try:
        yield
    except Exception as exc:
        log(f"WARNING | {name} | {type(exc).__name__}")
        raise
    else:
        log(f"DONE  | {name} | {time.monotonic()-start:.1f}s")
    finally:
        if actions:
            print("::endgroup::", flush=True)
