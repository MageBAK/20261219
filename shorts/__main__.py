import argparse
import json
from pathlib import Path

from .collect import collect
from .images import generate_images
from .plan import make_plan
from .render import render


def prepare(output):
    output.mkdir(exist_ok=True)
    metadata = collect()
    narration, plan = make_plan(metadata)
    (output / "plan.json").write_text(json.dumps({"source": metadata, "narration": narration,
        "plan": plan}, ensure_ascii=False, indent=2), encoding="utf-8")


def finish(output):
    data = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    generate_images(data["plan"], output / "images", data["source"].get("category_id"))
    render(data["narration"], data["plan"], output / "images", output, data["source"].get("category_id", 24))
    print("Created output/short.mp4 and output/thumbnail.png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "render", "all"), nargs="?", default="all")
    stage = parser.parse_args().stage
    output = Path("output")
    if stage in ("plan", "all"):
        prepare(output)
    if stage in ("render", "all"):
        finish(output)


if __name__ == "__main__":
    main()
