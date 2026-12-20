"""Generate one source-conditioned thumbnail after title and narration planning."""
import json
import re
from pathlib import Path
from PIL import Image, ImageOps
from .progress import log, audit
from .fresh_direction import visual_subjects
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
    subject = report.get("image_prompt", "")
    if not subject:
        raise ValueError("Fresh thumbnail direction is missing")
    try:
        analysis = report.get("analysis", {})
        top_subject, bottom_subject = visual_subjects(title, analysis, source.get("title") or title)
        # Generate the complete split-screen image in one diffusion call.
        # No per-panel quality assessment or retry is performed.
        top_prompt = str(top_subject).strip()
        bottom_prompt = str(bottom_subject).strip()
        prompt = (f"Vertical split-screen composition, sharp horizontal divider, "
                  f"top half: {top_prompt}, bottom half: {bottom_prompt}, "
                  "distinct scenes, cinematic lighting, no text, no watermark")
        # Preserve the source's rendering medium through image-to-image conditioning.
        prompt = ("Preserve the source image's visual medium, character design and game "
                  "art style. " + prompt)
        if original is not None:
            # Keep the entire source frame visible in the conditioning canvas.
            # The lower half provides a closer view of the same visual style.
            reference = Image.new("RGB", (576, 1024), "#181818")
            upper = ImageOps.pad(original, (576, 512), method=Image.Resampling.LANCZOS,
                                 color="#181818")
            lower = ImageOps.fit(original, (576, 512), method=Image.Resampling.LANCZOS,
                                 centering=(0.35, 0.5))
            reference.paste(upper, (0, 0))
            reference.paste(lower, (0, 512))
            upper.close()
            lower.close()
            try:
                background = generate_background(prompt, reference, reference_prepared=True,
                    reference_strength=0.55, reference_info={"mode": "source_style"}, seed=42)
            finally:
                reference.close()
        else:
            background = generate_background(prompt, None, fresh=True, seed=42)
        codes = [None, None]
        audit("thumbnail_single_image", prompt=prompt, attempts=1, quality_review=False)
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
            "image_prompt": subject, "panel_prompts": {"top": top_prompt, "bottom": bottom_prompt},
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
            "image_prompt": subject, "panel_prompts": {"top": top_prompt, "bottom": bottom_prompt},
            "generation": "single_split_image", "flag_artwork_codes": codes,
            "reference": "source-thumbnail.jpg" if original is not None else None, "comparison_source": "source-thumbnail.jpg", "image": "new_thumbnail.png",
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
