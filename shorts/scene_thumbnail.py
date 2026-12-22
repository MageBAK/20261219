"""Plan thumbnail lettering and render a vertical thumbnail from original source imagery."""
import json
import sys
from pathlib import Path

from .progress import audit, log

OUT = Path("output")


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def plan():
    from .four_shots import visual_direction
    from .redraw import redraw_prompt
    story = json.loads((OUT / "creative_story.json").read_text(encoding="utf-8"))
    profile = story["visual_profile"]
    shot = visual_direction(story["shots"][0], profile)
    prompt = redraw_prompt(shot)
    result = {"scene_visual": prompt, "rendering_style": shot["visual"].get("art_medium", ""),
              "visual_profile": profile, "shot": shot,
              "lettering_top": story["top_hook_line1"], "lettering_badge": story["top_hook_line2"],
              "image_prompt": prompt, "style_source": "observed_physical_profile", "story_title": story["title"]}
    write("scene_visual.json", result)
    audit("thumbnail_scene_plan", **result)
    log("SCENE | " + result["scene_visual"])


def render():
    """Reuse the exact opening shot and its native file without another model call."""
    from .overlays import banner_y, hook_image, prepare_type
    from PIL import Image
    from shutil import copyfile

    data = json.loads((OUT / "scene_visual.json").read_text(encoding="utf-8"))
    source = OUT / "video_images" / "01.png"
    copyfile(source.parent / "native" / source.name, OUT / "thumbnail_native.png")
    copyfile(source, OUT / "thumbnail_background.png")
    with Image.open(source) as background:
        final = background.convert("RGBA")
    top, badge = data["lettering_top"], data["lettering_badge"]
    font_name = prepare_type()
    panel = hook_image([line for line in (top, badge) if line])
    y = banner_y(data.get("visual_profile"))
    final.alpha_composite(panel, ((final.width-panel.width)//2, y))
    final.convert("RGB").save(OUT / "new_thumbnail.png")
    audit("thumbnail_final", source=str(source), reference_used=True,
          generation="img2img_first_shot", lettering_top=top, lettering_badge=badge,
          font=font_name, design="glass", y=y, output_size=list(final.size))
    log("OUTPUT | new_thumbnail.png | opening shot with banner")


if __name__ == "__main__":
    {"plan": plan, "render": render}[sys.argv[1]]()
