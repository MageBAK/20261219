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


def load_plan(output):
    return json.loads((output / "plan.json").read_text(encoding="utf-8"))


def images(output):
    data = load_plan(output)
    with stage("03 / Image generation"):
        generate_images(data["plan"], output / "images", data["source"].get("category_id", 24))


def video(output):
    data = load_plan(output)
    with stage("04 / Audio, captions and video"):
        render(data["narration"], data["plan"], output / "images", output,
               data["source"].get("category_id", 24))
    log("OUTPUT | output/short.mp4 | output/thumbnail.png | output/word_stream.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("plan", "images", "video", "render", "all"),
                        nargs="?", default="all")
    stage_name = parser.parse_args().stage
    output = Path("output")
    if stage_name in ("plan", "all"):
        prepare(output)
    if stage_name in ("images", "render", "all"):
        images(output)
    if stage_name in ("video", "render", "all"):
        video(output)


if __name__ == "__main__":
    main()
