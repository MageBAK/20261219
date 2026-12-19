import argparse
import json
from pathlib import Path

from .collect import collect, input_source
from .plan import make_plan, fallback_plan
from .progress import log, stage


def select_source(output):
    output.mkdir(parents=True, exist_ok=True)
    with stage("01 / YouTube selection"):
        metadata = collect()
        (output / "source.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2),
                                            encoding="utf-8")
        log(f"SELECTED | {metadata.get('title', 'input topic')}")
    return metadata


def prepare(output, source=None):
    metadata = json.loads(Path(source).read_text(encoding="utf-8")) if source else select_source(output)
    output.mkdir(parents=True, exist_ok=True)
    with stage("02 / Visual scene plan"):
        plan = make_plan(metadata)
        (output / "plan.json").write_text(json.dumps({"source": metadata, "plan": plan},
                                                     ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"Saved plan.json | {len(plan['scenes'])} scenes")


def load_plan(output):
    try:
        return json.loads((output / "plan.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        log("WARNING | plan unavailable; using input-based scenes")
        try:
            source = json.loads((output / "source.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            source = input_source()
        data = {"source": source, "plan": fallback_plan(source)}
        output.mkdir(parents=True, exist_ok=True)
        (output / "plan.json").write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return data


def warning_result(output, stage_name, exc):
    log(f"WARNING | {stage_name} unavailable | {type(exc).__name__}; continuing")
    output.mkdir(parents=True, exist_ok=True)
    with (output / "warnings.log").open("a", encoding="utf-8") as report:
        report.write(f"{stage_name}: {type(exc).__name__}: {exc}\n")


def images(output):
    from .images import generate_images
    data = load_plan(output)
    try:
        with stage("03 / Scene images"):
            generate_images(data["plan"], output / "images", data["source"].get("category_id", 24))
    except Exception as exc:
        warning_result(output, "image generation", exc)


def video(output):
    data = load_plan(output)
    try:
        from .render import render
        from .images import fallback_images
        fallback_images(output / "images", data["plan"])
        with stage("04 / Silent video"):
            render(data["plan"], output / "images", output, data["source"].get("category_id", 24))
        log("OUTPUT | output/short.mp4")
    except Exception as exc:
        warning_result(output, "video rendering", exc)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=("collect", "plan", "images", "video", "render", "all"),
                        nargs="?", default="all")
    parser.add_argument("--source", help="Previously selected source JSON")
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
