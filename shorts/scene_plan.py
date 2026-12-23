"""Produce a single thumbnail plan from pixels, independently of the script."""
import json
from pathlib import Path

from .four_shots import image_prompt
from .progress import audit, log
from .style_reference import source_visual

OUT = Path("output")


def extract_style():
    from PIL import Image
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    try:
        with Image.open(OUT / "source-thumbnail.jpg") as image:
            visual = source_visual(image, source)
    except OSError:
        visual = {}
    plan = {"rendering_style": visual.get("art_medium", ""), "palette": visual.get("colors", ""),
            "visual": visual, "video_id": source.get("video_id") or source.get("id")}
    (OUT / "style_plan.json").write_text(json.dumps(plan, ensure_ascii=False), encoding="utf-8")
    return plan


def main():
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    video_id = source.get("video_id") or source.get("id")
    cache = OUT / "style_plan.json"
    data = json.loads(cache.read_text(encoding="utf-8")) if cache.exists() else {}
    if not video_id or data.get("video_id") != video_id or "visual" not in data:
        data = extract_style()
    shot = {"visual": data["visual"], "framing": "wide shot", "focus": "environment"}
    result = {**data, "shot": shot, "scene_visual": image_prompt(shot)}
    audit("single_scene_plan", **result)
    (OUT / "scene_plan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"SCENE | thumbnail plan ready | style={result.get('rendering_style') or 'unknown'} | framing=wide")


if __name__ == "__main__":
    import sys
    extract_style() if "--style-only" in sys.argv else main()
