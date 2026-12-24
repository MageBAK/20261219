"""Plan thumbnail lettering and render a vertical thumbnail from original source imagery."""
import json
import sys
from pathlib import Path

from .progress import audit, log, artifact_read, artifact_write

OUT = Path(".")


def write(name, data):
    artifact_write(name, data)


def plan():
    from .four_shots import visual_direction
    from .redraw import redraw_prompt
    story = artifact_read("creative_story.json", {})
    profile = story["visual_profile"]
    first_shot = dict(story["shots"][0])
    frames = profile.get("frames") or {}
    cover_ref = "original" if frames.get("original") else first_shot.get("visual_ref")
    first_shot["visual_ref"] = cover_ref
    shot = visual_direction(first_shot, profile)
    prompt = redraw_prompt(shot)
    result = {"scene_visual": prompt, "rendering_style": shot["visual"].get("art_medium", ""),
              "visual_profile": profile, "shot": shot,
              "lettering_top": story["top_hook_line1"], "lettering_badge": story["top_hook_line2"],
              "image_prompt": prompt, "style_source": "observed_physical_profile", "cover_visual_ref": cover_ref, "story_title": story["title"]}
    write("scene_visual.json", result)
    audit("thumbnail_scene_plan", **result)
    log(f"SCENE | thumbnail plan ready | title={story['title']} | reference={cover_ref}")


def render():
    """Overlay the brush title on the independently generated cover frame."""
    from .overlays import banner_y, hook_image, prepare_type
    from PIL import Image

    data = artifact_read("scene_visual.json", {})
    source = OUT / "thumbnail_scene.png"
    if not source.is_file():
        raise FileNotFoundError("Independent cover frame thumbnail_scene.png was not generated")
    with Image.open(source) as background:
        final = background.convert("RGBA")
    top, badge = data["lettering_top"], data["lettering_badge"]
    font_name = prepare_type()
    panel = hook_image([line for line in (top, badge) if line])
    # Thumbnail title is centered vertically; the brush artwork itself is unchanged.
    y = max(0, (final.height-panel.height)//2)
    x = (final.width-panel.width)//2
    final.alpha_composite(panel, (x, y))
    final.convert("RGB").save(OUT / "thumbnail.png")
    audit("thumbnail_final", source=str(source), reference_used=True,
          generation="independent_cover", seed=7001,
          lettering_top=top, lettering_badge=badge,
          font=font_name, design="existing_yellow_brush_centered", placement="vertical_center", x=x, y=y,
          output_size=list(final.size))
    log("OUTPUT | thumbnail.png | existing brush title vertically centered")


if __name__ == "__main__":
    {"plan": plan, "render": render}[sys.argv[1]]()
