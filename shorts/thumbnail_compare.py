"""Generate one source-conditioned thumbnail after title and narration planning."""
import json
import re
from pathlib import Path
from PIL import Image
from .progress import log, audit
from .fresh_direction import panel_prompt, visual_subjects
from .flag_artwork import flag_code, render_flag
from .quality_review import reviewed_panel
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
        analysis = report.get("analysis", {})
        top_subject, bottom_subject = visual_subjects(title, analysis, source.get("title") or title)
        top_prompt = panel_prompt(top_subject, title)
        bottom_prompt = panel_prompt(bottom_subject, source.get("title") or title)
        codes = [flag_code(top_subject), flag_code(bottom_subject)]
        panels = []
        for index, (code, prompt, position) in enumerate(zip(codes, (top_prompt, bottom_prompt), ("top", "bottom"))):
            if code:
                log(f"ARTWORK | {position} | verified flag geometry | {code}")
                panels.append(render_flag(code, variant=index))
            else:
                panels.append(reviewed_panel(
                    lambda current: generate_background(prompt, None, fresh=True, seed=current, panel=position),
                    position, seed=42+index))
        top, bottom = panels
        audit("panel_renderers", flag_codes=codes, renderer="flag_artwork_or_sd_turbo")
        background = Image.new("RGB", (top.width, top.height + bottom.height))
        background.paste(top, (0, 0))
        background.paste(bottom, (0, top.height))
        top.close()
        bottom.close()
        audit("thumbnail_panels", top_prompt=top_prompt, bottom_prompt=bottom_prompt)
        result = engraved_nameplate(background, hook, placement="top")
        result.save(OUT / "new_thumbnail.png")
        comparison(original, result, {"original_title": source.get("title", ""), "new_title": title}, [])
        (OUT / "thumbnail_review.json").write_text(json.dumps({
            "original_title": source.get("title"), "new_title": title,
            "narration": narration, "thumbnail_hook": hook,
            "image_prompt": subject, "panel_prompts": {"top": top_prompt, "bottom": bottom_prompt},
            "generation": "independent_panels", "flag_artwork_codes": codes,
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
