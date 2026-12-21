"""Generate one source-conditioned thumbnail after title and narration planning."""
import json
import re
from pathlib import Path
from PIL import Image, ImageOps, ImageFilter, ImageDraw
from .progress import log, audit
from .thumbnail_review import (generate_background, engraved_nameplate,
                               thumbnail_text, short_thumbnail_hook, font, PIPELINES)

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


def compose_with_title_space(image, label):
    """Reserve a title area above the scene and blend its edges."""
    width, height = 1080, 1920
    image = image.convert("RGB")
    canvas = ImageOps.fit(image, (width, height)).filter(ImageFilter.GaussianBlur(48))
    canvas = Image.blend(canvas, Image.new("RGB", canvas.size, "#130d21"), 0.55)
    scale = min(width / image.width, 1650 / image.height)
    scene = image.resize((round(image.width * scale), round(image.height * scale)), Image.Resampling.LANCZOS)
    mask = Image.new("L", scene.size, 0)
    edge = 32
    ImageDraw.Draw(mask).rectangle((edge, edge, scene.width-edge, scene.height-edge), fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(edge / 2))
    x, y = (width-scene.width)//2, height-scene.height
    canvas.paste(scene, (x, y), mask)
    draw = ImageDraw.Draw(canvas)
    text = " ".join(str(label).upper().split()) or "CLOSER LOOK"
    for size in range(110, 39, -2):
        face = font(size)
        box = draw.textbbox((0, 0), text, font=face, stroke_width=5)
        if box[2]-box[0] <= width-100 and box[3]-box[1] <= 150:
            break
    draw.text((width//2, 115), text, font=face, anchor="mm", fill="#fff4cc",
              stroke_width=5, stroke_fill="#181023")
    audit("thumbnail_lettering", label=text, placement="reserved_top",
          scene_box=[x, y, x+scene.width, y+scene.height])
    return canvas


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
        scene_plan = json.loads((OUT / "scene_plan.json").read_text(encoding="utf-8"))
        medium = scene_plan["rendering_style"]
        direction = scene_plan["scene_visual"]
        palette_names = scene_plan["palette"]
        if "roblox" in medium.lower() and re.search(r"\b(avatar|character|person)\b", direction, re.I):
            # Describe the subject once. Long portrait prompts can repeat heads.
            medium = "glossy stylized 3D Roblox render"
            direction = re.sub(r"^\s*(?:a|an|one|single|the)\s+", "", direction, flags=re.I)
            direction = "one " + direction
            prompt = f"{direction.rstrip(' .')}, head and shoulders portrait, {medium}, {palette_names} lighting"
        else:
            prompt = f"{direction.rstrip(' .')}, {medium}, {palette_names}, cinematic lighting"
        subject = prompt
        background = generate_background(prompt, None, fresh=True, seed=42)
        audit("thumbnail_single_image", prompt=prompt, attempts=1, quality_review=False,
              style_palette=palette, source_medium=medium, scene_visual=direction)
        from .progress import timed
        with timed("compose"):
            result = compose_with_title_space(background, hook)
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
