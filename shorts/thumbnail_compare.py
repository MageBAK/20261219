"""Generate one source-conditioned thumbnail after title and narration planning."""
import json
import re
from pathlib import Path
from PIL import Image
from .progress import log, audit
from .thumbnail_review import (generate_background, engraved_nameplate,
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
    try:
        # Extract only palette and rendering-medium cues from the source.
        # The source composition is never used as the generation canvas.
        palette = []
        if original is not None:
            colors = original.resize((96, 96)).quantize(colors=5).convert("RGB")
            palette = ["#%02x%02x%02x" % rgb for _, rgb in
                       sorted(colors.getcolors(96 * 96), reverse=True)[:5]]
            colors.close()
        from .style_reference import style_cue
        medium = style_cue(original, source)
        # Keep the visual subject near the beginning of the diffusion prompt.
        # Narration remains intact in the audit and report.
        direction = str(report.get("analysis", {}).get("visual_top") or "").strip()
        if not direction:
            direction = title
        direction = direction.strip(" .,")
        direction = " ".join(direction.split()[:28])
        palette_names = __import__("shorts.thumbnail_review", fromlist=["thumbnail_palette"]).thumbnail_palette(original)
        prompt = (f"{medium}, {direction}, one cohesive scene, "
                  f"{title}, {palette_names}, cinematic lighting, clear focal subject, "
                  "new composition, no text, no watermark")
        subject = prompt
        background = generate_background(prompt, None, fresh=True, seed=42)
        audit("thumbnail_single_image", prompt=prompt, attempts=1, quality_review=False,
              style_palette=palette, source_medium=medium)
        result = engraved_nameplate(background, hook, placement="top")
        result.save(OUT / "new_thumbnail.png")
        input_data = {
            "video_id": source.get("video_id"),
            "title": source.get("title"),
            "description": source.get("description"),
            "selected_comments": report.get("comment_sample", []),
            "thumbnail": "source-thumbnail.jpg" if original is not None else None,
        }
        output_data = {
            "title": title, "narration": narration, "thumbnail_hook": hook,
            "image_prompt": subject, "style_palette": palette,
            "image": "new_thumbnail.png",
        }
        comparison_data = {
            "title_changed": title != source.get("title"),
            "source_title_words": len(str(source.get("title") or "").split()),
            "output_title_words": len(title.split()),
            "narration_words": len(narration.split()),
        }
        audit("input_output_comparison", input=input_data, output=output_data, comparison=comparison_data)
        (OUT / "thumbnail_review.json").write_text(json.dumps({
            "original_title": source.get("title"), "new_title": title,
            "narration": narration, "thumbnail_hook": hook,
            "image_prompt": subject, "style_palette": palette,
            "generation": "single_scene",
            "style_reference": "source-thumbnail.jpg" if original is not None else None, "comparison_source": "source-thumbnail.jpg", "image": "new_thumbnail.png",
            "input_data": input_data, "output_data": output_data, "data_comparison": comparison_data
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
