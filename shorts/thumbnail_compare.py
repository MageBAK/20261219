"""Generate one source-conditioned thumbnail after title and narration planning."""
import json
import re
from pathlib import Path
from PIL import Image
from .progress import log, audit
from .thumbnail_review import (generate_background, engraved_nameplate, comparison,
                               thumbnail_text, short_thumbnail_hook, PIPELINES)

OUT = Path("output")


def hook_from_title(title):
    if (re.search(r"\b(UK|Britain|British)\b", title, re.I)
            and re.search(r"\bAustralia(?:n)?\b", title, re.I)):
        return "UK OR AUSTRALIA?"
    contrast = re.search(r"\b([A-Z][A-Za-z]{1,15})\s+flagged as\s+([A-Z][A-Za-z]{1,15})\b", title)
    if contrast:
        return f"{contrast.group(1)} OR {contrast.group(2)}?"
    match = re.search(r"\b(one|two|three|[1-3])\s+or\s+(one|two|three|[1-3])\b", title, re.I)
    if match:
        return f"{match.group(1)} OR {match.group(2)}?"
    return short_thumbnail_hook(thumbnail_text(title), "CLOSER LOOK")


def main():
    report = json.loads((OUT / "interest_review.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    title = report.get("title_generation", {}).get("title")
    narration = report.get("narration", {}).get("text", "")
    if not title:
        log("WARN | thumbnail | no generated title")
        return
    original = None
    try:
        with Image.open(OUT / "source-thumbnail.jpg") as image:
            original = image.convert("RGB")
    except OSError:
        log("WARN | thumbnail | original unavailable; comparison will omit it")
    hook = hook_from_title(title)
    subject = report.get("image_prompt", "")
    if not subject:
        raise ValueError("Fresh thumbnail direction is missing")
    try:
        background = generate_background(subject, None, fresh=True, seed=42)
        result = engraved_nameplate(background, hook, placement="top")
        result.save(OUT / "new_thumbnail.png")
        comparison(original, result, {"original_title": source.get("title", ""), "new_title": title}, [])
        (OUT / "thumbnail_review.json").write_text(json.dumps({
            "original_title": source.get("title"), "new_title": title,
            "narration": narration, "thumbnail_hook": hook,
            "image_prompt": subject, "generation": "text_to_image",
            "reference": None, "comparison_source": "source-thumbnail.jpg", "image": "new_thumbnail.png",
            "comparison": "thumbnail_comparison.png"
        }, ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"THUMBNAIL | generated | {hook} | new_thumbnail.png")
    except Exception as exc:
        log(f"WARN | thumbnail generation | {type(exc).__name__} | {str(exc)[:300]}")
        raise
    finally:
        PIPELINES.clear()
        if original is not None:
            original.close()


if __name__ == "__main__":
    main()
