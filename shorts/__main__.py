import argparse
import json
from pathlib import Path

from .collect import collect
from .images import generate_images
from .plan import make_plan
from .progress import log, stage
from .render import render


def prepare(output):
    output.mkdir(parents=True, exist_ok=True)
    with stage("01 / YouTube selection"):
        metadata = collect()
        log(f"Selected US chart rank {metadata['chart_rank']} | {metadata['video_id']}")
    with stage("02 / English narration and visual plan"):
        narration, plan = make_plan(metadata)
        (output / "plan.json").write_text(json.dumps({"source": metadata, "narration": narration,
            "plan": plan}, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Saved plan.json | {len(narration.split())} words | {len(plan['scenes'])} scenes")


def finish(output):
    data = json.loads((output / "plan.json").read_text(encoding="utf-8"))
    category = data["source"].get("category_id", 24)
    with stage("03 / Image generation"):
        generate_images(data["plan"], output / "images", category)
    with stage("04 / Audio, captions and video"):
        render(data["narration"], data["plan"], output / "images", output, category)
    log("OUTPUT | output/short.mp4 | output/thumbnail.png | output/word_stream.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "render", "all"), nargs="?", default="all")
    stage_name = parser.parse_args().stage
    output = Path("output")
    if stage_name in ("plan", "all"):
        prepare(output)
    if stage_name in ("render", "all"):
        finish(output)


if __name__ == "__main__":
    main()
