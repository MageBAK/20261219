"""Plan thumbnail lettering and render a vertical thumbnail from original source imagery."""
import json
import sys
from pathlib import Path

from .progress import audit, log

OUT = Path("output")


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def plan():
    from .four_shots import image_prompt, visual_direction
    story = json.loads((OUT / "creative_story.json").read_text(encoding="utf-8"))
    profile = story["visual_profile"]
    shot = visual_direction(story["shots"][0], profile)
    prompt = image_prompt(shot)
    result = {"scene_visual": prompt, "rendering_style": shot["visual"].get("art_medium", ""),
              "visual_profile": profile, "shot": shot,
              "lettering_top": story["top_hook_line1"], "lettering_badge": story["top_hook_line2"],
              "image_prompt": prompt, "style_source": "observed_physical_profile", "story_title": story["title"]}
    write("scene_visual.json", result)
    audit("thumbnail_scene_plan", **result)
    log("SCENE | " + result["scene_visual"])


def compose_portrait(square):
    """Preserve the complete square and feather its upper edge into a sky-colored canvas."""
    from PIL import Image, ImageDraw, ImageStat
    square = square.convert("RGB")
    width, height, boundary, feather = 1080, 1920, 840, 320
    tile = square.resize((width, width), Image.Resampling.LANCZOS)
    from PIL import ImageFilter, ImageEnhance
    edge = tile.crop((0, 0, width, 20)).resize((width, 1), Image.Resampling.BOX)
    edge = edge.filter(ImageFilter.GaussianBlur(12))
    canvas = Image.new("RGB", (width, height))
    for y in range(boundary):
        row = ImageEnhance.Brightness(edge).enhance(0.58 + 0.42 * (y / boundary) ** 0.8)
        canvas.paste(row, (0, y))
    canvas.paste(tile, (0, boundary))
    for y in range(feather):
        row = tile.crop((0, y, width, y + 1))
        canvas.paste(Image.blend(edge, row, y / max(1, feather - 1)), (0, boundary + y))
    return canvas


def render():
    from .source_reframe import reframe, source_images
    from .overlays import BANNER_Y, hook_image, prepare_type
    from PIL import Image

    data = json.loads((OUT / "scene_visual.json").read_text(encoding="utf-8"))
    sources = source_images(OUT)
    if not sources:
        raise FileNotFoundError("Original thumbnail and source captures are missing")
    # The thumbnail uses the original source image, favoring the right-side subject
    # when a portrait crop is possible (common for thumbnails with left-side text).
    source_name, source, analysis = sources[0]
    visual_objects = analysis.get("visual_objects") or []
    primary = max(visual_objects, key=lambda item: (
        item["confidence"] * (item["bbox"][2]-item["bbox"][0]) *
        (item["bbox"][3]-item["bbox"][1]))) if visual_objects else None
    background, layout = reframe(
        source, prefer_right=True,
        subject_box=primary["bbox"] if primary else None,
        text_objects=analysis["text_objects"],
        foreground_mask=analysis.get("foreground_mask"), return_layout=True)
    background.save(OUT / "thumbnail_background.png")
    final = background.convert("RGBA")
    top, badge = data["lettering_top"], data["lettering_badge"]
    font_name = prepare_type()
    panel = hook_image([top, badge])
    final.alpha_composite(panel, ((final.width-panel.width)//2, BANNER_Y))
    final.convert("RGB").save(OUT / "new_thumbnail.png")
    audit("thumbnail_final", source=source_name, reference_used=True,
          visual_object=primary, layout=layout,
          generation="disabled", lettering_top=top, lettering_badge=badge,
          font=font_name, design="glass", y=BANNER_Y, output_size=list(final.size))
    log("OUTPUT | new_thumbnail.png | source image reframed | no diffusion inference")


if __name__ == "__main__":
    {"plan": plan, "render": render}[sys.argv[1]]()
