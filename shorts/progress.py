"""Readable progress for local runs and GitHub Actions."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import sys
import threading
import time
import json
from pathlib import Path

_LOCK = threading.Lock()


RESULT_FILE = Path("shorts_result.json")
STAGE_BY_ARTIFACT = {
    "source_api.json": "01_source", "comments_api.json": "01_source",
    "interest_analysis.json": "02_interest", "creative_visuals.json": "03_visual",
    "creative_brief.json": "04_story", "creative_story.json": "04_story",
    "vision_profile.json": "04_story", "scene_visual.json": "05_video_plan",
    "video_plan.json": "05_video_plan", "speech_timing.json": "06_audio",
    "word_stream.json": "07_render", "render_result.json": "07_render",
}


def artifact_read(name, default=None):
    """Read one named result from the unified, ordered pipeline artifact."""
    try:
        data = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
        for step in data.get("steps", {}).values():
            if name in step.get("outputs", {}):
                return step["outputs"][name]
    except (OSError, ValueError, TypeError):
        pass
    return default


def artifact_write(name, value, *, stage_name=None, inputs=None):
    """Merge stage input/output into one file; do not create per-stage text files."""
    stage_name = stage_name or STAGE_BY_ARTIFACT.get(name, "07_render")
    with _LOCK:
        try:
            data = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            data = {"schema": "shorts.pipeline.v1", "steps": {}}
        step = data.setdefault("steps", {}).setdefault(stage_name, {"inputs": {}, "outputs": {}})
        if inputs:
            step.setdefault("inputs", {}).update(inputs)
        step.setdefault("outputs", {})[name] = value
        data["updated_at_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        RESULT_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def audit(kind, **details):
    """Keep prompts and execution records inside the same pipeline artifact."""
    record = {"time_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
              "kind": kind, **details}
    try:
        with _LOCK:
            try:
                data = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                data = {"schema": "shorts.pipeline.v1", "steps": {}}
            stage_name = ("01_source" if any(word in kind for word in ("source", "youtube", "comment", "selection"))
                          else "02_interest" if any(word in kind for word in ("interest", "brief"))
                          else "03_visual" if any(word in kind for word in ("visual", "vision", "detector"))
                          else "04_story" if ("story" in kind or "universal" in kind)
                          else "05_video_plan" if ("scene" in kind or "thumbnail" in kind)
                          else "06_audio" if ("audio" in kind or "timing" in kind)
                          else "07_render")
            step = data.setdefault("steps", {}).setdefault(stage_name, {"inputs": {}, "outputs": {}})
            step.setdefault("events", []).append(record)
            data["updated_at_utc"] = record["time_utc"]
            RESULT_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        log("WARN | pipeline artifact unavailable")
@contextmanager
def quiet_output():
    """Suppress routine third-party stdout/stderr; reveal captured output on failure."""
    captured = io.StringIO()
    try:
        with redirect_stdout(captured), redirect_stderr(captured):
            yield
    except Exception:
        details = captured.getvalue().strip()
        if details:
            print(details[-6000:], file=sys.stderr, flush=True)
        raise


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
