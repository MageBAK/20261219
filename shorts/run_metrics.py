"""Measure workflow stages and summarize recorded durations."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

OUT = Path("output")


def main():
    mode = sys.argv[1]
    if mode == "run":
        from .progress import timed
        with timed(sys.argv[2]):
            return subprocess.call(sys.argv[4:])
    if mode == "summary":
        records = []
        path = OUT / "prompt_audit.jsonl"
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                try:
                    item = json.loads(line)
                    if item.get("kind") == "timing":
                        records.append(item)
                except ValueError:
                    continue
        totals = {}
        for item in records:
            name = item["name"]
            totals[name] = round(totals.get(name, 0) + item["seconds"], 3)
        start = Path(os.environ.get("RUNNER_TEMP", "/tmp")) / "shorts-start"
        if start.exists():
            totals["total_seconds_since_checkout"] = round(time.time() - float(start.read_text()), 3)
        OUT.mkdir(exist_ok=True)
        (OUT / "timings.json").write_text(json.dumps(totals, indent=2), encoding="utf-8")
        print(json.dumps(totals, indent=2), flush=True)
        return 0
    raise SystemExit("Usage: timing run LABEL -- COMMAND | summary")


if __name__ == "__main__":
    sys.exit(main())
