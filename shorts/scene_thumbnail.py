"""Plan one original visual scene, then render a single text-to-image thumbnail."""
import json
import sys
from pathlib import Path

from .progress import audit, log

OUT = Path("output")
def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def plan():
    from .universal import build_universal_sd_prompt
    story = json.loads((OUT / "creative_story.json").read_text(encoding="utf-8"))
    profile = story["visual_profile"]
    shot = story["shots"][0]
    if "visual" in shot:
        from .four_shots import image_prompt
        prompt = image_prompt(shot)
    else:
        prompt = build_universal_sd_prompt(profile, shot["action"], "centered cinematic close view", shot["focus"],
                                           shot_subject=shot.get("subject", ""), shot_background=shot.get("background", ""))
    result = {"scene_visual": shot.get("action") or prompt, "rendering_style": profile["art_medium"],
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
    from .thumbnail_review import generate_background
    data = json.loads((OUT / "scene_visual.json").read_text(encoding="utf-8"))
    # One fresh text-to-image inference. The source image is never passed to the generator.
    background = generate_background(data["image_prompt"], None, fresh=True, seed=42,
                                     universal_profile=data.get("visual_profile"), universal_shot=data.get("shot"))
    background.save(OUT / "thumbnail_background.png")
    final = background.convert("RGBA")
    from .overlays import BANNER_Y, hook_image, prepare_type
    top, badge = data["lettering_top"], data["lettering_badge"]
    font_name = prepare_type()
    panel = hook_image([top, badge])
    final.alpha_composite(panel, ((final.width-panel.width)//2, BANNER_Y))
    final.convert("RGB").save(OUT / "new_thumbnail.png")
    audit("thumbnail_final", candidates=1, seed=42, lettering_top=top, lettering_badge=badge,
          font=font_name, design="glass", y=BANNER_Y)
    log("OUTPUT | new_thumbnail.png")


if __name__ == "__main__":
    {"plan": plan, "render": render}[sys.argv[1]]()
