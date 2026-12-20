"""English title, audience interest and thumbnail review."""
import json
import os
from pathlib import Path
from .plan import generate, read_object
from .prompts import build_input, get_prompt, output_schema
from .progress import log
from .visual_review import collect_comments
from .thumbnail_review import (download_source, generate_background, engraved_nameplate,
                               short_thumbnail_hook, comparison)

OUT = Path("output")


def plan():
    OUT.mkdir(exist_ok=True)
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    collected = collect_comments(source.get("video_id"))
    comments = sorted(collected["comments"], key=lambda c: (c["likes"], c["replies"]), reverse=True)
    sample = [{"text": c["text"], "likes": c["likes"], "replies": c["replies"]}
              for c in comments[:20]]
    inputs = build_input("INTEREST_REVIEW", original_title=source.get("title", ""), comments=sample)
    result = {}
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            raw = generate(get_prompt("INTEREST_REVIEW"), inputs, 900,
                           response_schema=output_schema("INTEREST_REVIEW"))
            result = read_object(raw)
        except Exception as exc:
            log(f"WARN | audience review | {type(exc).__name__}")
    title = source.get("title", "Audience Review")
    result.setdefault("interest", "Insufficient comment evidence to identify a reliable interest.")
    result.setdefault("evidence", [])
    result.setdefault("title", title)
    result.setdefault("narration", "The available comments do not establish a clear audience interest.")
    result.setdefault("thumbnail_visual", "A clean editorial composition with a single prominent focal point")
    result.setdefault("thumbnail_lettering", "CLOSER LOOK")
    result.setdefault("change_rationale", "A single focal point is intended to improve readability. "
                      "There is insufficient evidence to identify a specific audience preference.")
    result["original_title"] = title
    result["comment_status"] = collected["status"]
    result["comment_sample_size"] = len(sample)
    result["comment_sample"] = sample
    (OUT / "interest_review.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"REVIEW | {len(sample)} comments | {result['title']}")


def render():
    review = json.loads((OUT / "interest_review.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    original, _, _ = download_source(source)
    os.environ["SHORTS_CREATIVE_STORY"] = "1"
    label = short_thumbnail_hook(review.get("thumbnail_lettering"), "Closer Look")
    image = generate_background(review["thumbnail_visual"], None, thumbnail_label=label, seed=42)
    image = engraved_nameplate(image, label, placement="top")
    image.save(OUT / "new_thumbnail.png")
    comparison(original, image, {"original_title": review["original_title"], "new_title": review["title"]}, [])
    lines = ["# Audience Interest Review", "", "## Original title", review["original_title"], "",
             "## What interested viewers", review["interest"], "", "## Comment evidence"]
    lines.extend("- " + item for item in review["evidence"])
    lines.extend(["", "## New title", review["title"], "", "## Narration", review["narration"], "",
                  "## Thumbnail concept", review["thumbnail_visual"], "", "## Thumbnail hook", label, "",
                  "## What changed and why", review["change_rationale"], "",
                  "See thumbnail_comparison.png for the original and generated thumbnail."])
    (OUT / "interest_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log("OUTPUT | English interest review and thumbnail comparison")


if __name__ == "__main__":
    {"plan": plan, "render": render}[__import__("sys").argv[1]]()
