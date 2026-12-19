import argparse
import json
from pathlib import Path

from .collect import collect
from .plan import make_plan
from .progress import log, stage


def select_source(output):
    output.mkdir(parents=True, exist_ok=True)
    with stage("01 / YouTube selection"):
        metadata = collect()
        (output / "source.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        log(f"SELECTED | US chart rank {metadata['chart_rank']} | {metadata['video_id']}")
    return metadata


def prepare(output, source=None):
    metadata = (json.loads(Path(source).read_text(encoding="utf-8"))
                if source else select_source(output))
    output.mkdir(parents=True, exist_ok=True)
    with stage("02 / English narration and visual plan"):
        narration, plan = make_plan(metadata)
        (output / "plan.json").write_text(json.dumps({"source": metadata, "narration": narration,
            "plan": plan}, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Saved plan.json | {len(narration.split())} words | {len(plan['scenes'])} scenes")


def load_plan(output):
    return json.loads((output / "plan.json").read_text(encoding="utf-8"))


def images(output):
    from .images import generate_images
    data = load_plan(output)
    with stage("03 / Image generation"):
        generate_images(data["plan"], output / "images", data["source"].get("category_id", 24))


def video(output):
    from .render import render
    data = load_plan(output)
    with stage("04 / Audio, captions and video"):
        render(data["narration"], data["plan"], output / "images", output,
               data["source"].get("category_id", 24))
    log("OUTPUT | output/short.mp4 | output/thumbnail.png | output/word_stream.json")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "plan", "images", "video", "render", "all"),
                        nargs="?", default="all")
    parser.add_argument("--source", help="Previously selected source JSON for planning")
    args = parser.parse_args()
    output = Path("output")
    if args.stage == "collect":
        select_source(output)
    if args.stage in ("plan", "all"):
        prepare(output, args.source)
    if args.stage in ("images", "render", "all"):
        images(output)
    if args.stage in ("video", "render", "all"):
        video(output)


if __name__ == "__main__":
    main()
