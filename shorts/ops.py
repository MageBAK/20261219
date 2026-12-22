"""Manage external tools and the temporary language-model server."""
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen

from .progress import log, stage, audit


def tail(path, count=12):
    return "\n".join(path.read_text(encoding="utf-8", errors="replace").splitlines()[-count:])


def run_quiet(label, command):
    with stage(label), tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "system.log"
        started = time.monotonic()
        with path.open("w", encoding="utf-8") as output:
            process = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            try:
                while process.poll() is None:
                    try:
                        process.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        log(f"RUNNING | {label} | {time.monotonic()-started:.0f}s")
            finally:
                if process.poll() is None:
                    process.terminate()
                    process.wait()
        if process.returncode:
            print(tail(path), flush=True)
            raise RuntimeError(f"{label} exited with code {process.returncode}")
        with path.open(encoding="utf-8", errors="replace") as output:
            warnings = sum("warning:" in line.lower() for line in output)
        if warnings:
            log(f"SYSTEM | {label} | {warnings} non-fatal warning lines suppressed")


def stop(process):
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=20)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()



def run_qwen_commands(commands, label):
    """Run model-dependent stages under a bounded Qwen lifetime."""
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "llama.log"
        with path.open("w", encoding="utf-8") as output:
            threads = int(os.environ.get("QWEN_THREADS", "4"))
            command = ["./llama-build/bin/llama-server", "-m", "models/qwen.gguf",
                       "--host", "127.0.0.1", "--port", "8080", "-c", "16384",
                       "-np", "1", "-t", str(threads), "--alias", "qwen3-4b-instruct-2507"]
            log(f"ENGINE | loading Qwen | {label} | 1 slot / {threads} threads / 16384 context")
            load_started = time.monotonic()
            server = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline and server.poll() is None:
                    try:
                        with urlopen("http://127.0.0.1:8080/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError, OSError):
                        pass
                    time.sleep(2)
                else:
                    print(tail(path), flush=True)
                    raise RuntimeError("Qwen server did not become ready")
                audit("timing", name="qwen_load", seconds=round(time.monotonic() - load_started, 3))
                log("ENGINE | Qwen ready")
                for command_args in commands:
                    subprocess.run(command_args, check=True)
            finally:
                stop(server)
                log(f"ENGINE | Qwen stopped | {label}")


def run_interest_pipeline():
    """Select and analyze under Qwen, then run SmolVLM alone before reloading Qwen."""
    selection_and_analysis = (
        "import os; "
        "from shorts.select_video import main as select_video; "
        "from shorts.interest_only import collect, analyze; "
        "select_video(); "
        "collect(os.environ['SOURCE_VIDEO_ID'], 10); "
        "analyze()"
    )
    run_qwen_commands(
        [[sys.executable, "-u", "-c", selection_and_analysis]],
        "video selection and audience analysis",
    )
    if os.environ.get("SHORTS_CREATIVE_STORY") != "1":
        return

    # Vision inference runs with Qwen fully stopped.
    subprocess.run([sys.executable, "-u", "-m", "shorts.creative_story", "visuals"], check=True)

    # Re-load Qwen only after SmolVLM has been released and its results persisted.
    commands = [[sys.executable, "-u", "-m", "shorts.creative_story", "story"]]
    if os.environ.get("SHORTS_SCENE_THUMBNAIL") == "1":
        commands.append([sys.executable, "-u", "-m", "shorts.scene_thumbnail", "plan"])
    if os.environ.get("SHORTS_CREATIVE_VIDEO") == "1":
        commands.append([sys.executable, "-u", "-m", "shorts.creative_video", "plan"])
    run_qwen_commands(commands, "story and video planning")

def plan_with_server(mode="plan"):
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "llama.log"
        with path.open("w", encoding="utf-8") as output:
            threads = int(os.environ.get("QWEN_THREADS", "4"))
            command = ["./llama-build/bin/llama-server", "-m", "models/qwen.gguf",
                       "--host", "127.0.0.1", "--port", "8080", "-c", "16384",
                       "-np", "1", "-t", str(threads), "--alias", "qwen3-4b-instruct-2507"]
            log(f"ENGINE | loading Qwen | 1 slot / {threads} threads / 16384 context")
            load_started = time.monotonic()
            server = subprocess.Popen(command, stdout=output, stderr=subprocess.STDOUT)
            try:
                deadline = time.monotonic() + 900
                while time.monotonic() < deadline and server.poll() is None:
                    try:
                        with urlopen("http://127.0.0.1:8080/health", timeout=2) as response:
                            if response.status == 200:
                                break
                    except (URLError, TimeoutError, OSError):
                        pass
                    time.sleep(2)
                else:
                    print(tail(path), flush=True)
                    raise RuntimeError("Qwen server did not become ready")
                audit("timing", name="qwen_load", seconds=round(time.monotonic() - load_started, 3))
                log("ENGINE | Qwen ready")
                if mode == "interest-only":
                    from .select_video import main as select_video
                    select_video()
                    subprocess.run([sys.executable, "-u", "-m", "shorts.interest_only", "collect"], check=True)
                    command = [sys.executable, "-u", "-m", "shorts.interest_only", "analyze"]
                elif mode == "thumbnail-scene":
                    command = [sys.executable, "-u", "-m", "shorts.scene_plan"]
                elif mode == "interest-plan":
                    command = [sys.executable, "-u", "-m", "shorts.interest_review", "plan"]
                elif mode == "input-report":
                    command = [sys.executable, "-u", "-m", "shorts.input_review"]
                elif mode == "visual-plan":
                    command = [sys.executable, "-u", "-m", "shorts.visual_review", "plan"]
                elif mode == "thumbnail-title":
                    command = [sys.executable, "-u", "-m", "shorts.thumbnail_review", "title"]
                else:
                    command = [sys.executable, "-u", "-m", "shorts", "plan"]
                    if Path("output/source.json").exists():
                        command.extend(["--source", "output/source.json"])
                subprocess.run(command, check=True)
                if mode == "interest-only" and os.environ.get("SHORTS_CREATIVE_VIDEO") == "1":
                    subprocess.run([sys.executable, "-u", "-m", "shorts.creative_video", "plan"], check=True)
            finally:
                stop(server)
                log("ENGINE | Qwen stopped")


def main():
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    if sys.argv[1:] in (["plan"], ["thumbnail-title"], ["thumbnail-scene"], ["visual-plan"], ["input-report"], ["interest-plan"], ["interest-only"]):
        mode = sys.argv[1]
        try:
            if mode == "interest-only":
                run_interest_pipeline()
            else:
                plan_with_server(mode)
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            if mode == "interest-only":
                raise
            log(f"WARNING | Qwen unavailable | {type(exc).__name__}; using input-based plan")
            if mode == "thumbnail-scene":
                command = [sys.executable, "-u", "-m", "shorts.scene_plan"]
            elif mode == "interest-plan":
                command = [sys.executable, "-u", "-m", "shorts.interest_review", "plan"]
            elif mode == "input-report":
                command = [sys.executable, "-u", "-m", "shorts.input_review"]
            elif mode == "visual-plan":
                command = [sys.executable, "-u", "-m", "shorts.visual_review", "plan"]
            elif mode == "thumbnail-title":
                command = [sys.executable, "-u", "-m", "shorts.thumbnail_review", "title"]
            else:
                command = [sys.executable, "-u", "-m", "shorts", "plan"]
                if Path("output/source.json").exists():
                    command.extend(["--source", "output/source.json"])
            subprocess.run(command, env={**os.environ, "SHORTS_OFFLINE": "1"}, check=False)
    elif len(sys.argv) >= 5 and sys.argv[1] == "run" and sys.argv[3] == "--":
        run_quiet(sys.argv[2], sys.argv[4:])
    else:
        raise SystemExit("Usage: python -m shorts.ops plan | run LABEL -- COMMAND ...")


if __name__ == "__main__":
    main()
