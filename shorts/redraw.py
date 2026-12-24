"""Create vertical scene assets by re-editing only the original thumbnail/capture frames.

No diffusion/T2I/Img2Img generation is performed here. Every visible foreground
pixel comes from one of the supplied source images; only a blurred extension
of that same source is used as the portrait background.
"""
import json
from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

from .images import finish_portrait
from .progress import audit, log, artifact_read

NATIVE = (432, 768)
PORTRAIT = (1080, 1920)


def redraw_prompt(shot, tokenizer=None):
    """Compatibility helper for thumbnail planning; not used to create images."""
    v = shot.get("visual") or {}
    subject = v.get("subject", "")
    style = v.get("art_medium", "")
    environment = v.get("environment", "")
    return ", ".join(value.strip() for value in
                     (subject, style, environment, "source image re-edit only", "no new subjects")
                     if isinstance(value, str) and value.strip())


def _load_source_frames(output):
    """Resolve logical original/capture refs to validated source images."""
    from .source_reframe import source_images

    candidates = source_images(output)
    frames = {}
    for filename, image, analysis in candidates:
        ref = "original" if filename == "original_thumbnail.png" else Path(filename).stem
        frames[ref] = (image.copy(), analysis, filename)
    if not frames:
        raise FileNotFoundError(
            "No valid original_thumbnail.png or capture_1..capture_12 source frames"
        )
    return frames


def _select_reference(ref, frames):
    """Use the requested visual_ref, then original, then the best validated capture."""
    if ref and ref in frames:
        image, analysis, filename = frames[ref]
        return ref, (image.copy(), analysis, filename), "exact_visual_ref"
    if "original" in frames:
        image, analysis, filename = frames["original"]
        return "original", (image.copy(), analysis, filename), "fallback_original"
    selected = next(iter(frames))
    image, analysis, filename = frames[selected]
    return selected, (image.copy(), analysis, filename), "fallback_best_valid_source"


def _portrait_reedit(source, *, is_thumbnail=False, size=NATIVE):
    """Keep the complete source frame intact over a blurred, source-derived 9:16 canvas."""
    source = ImageOps.exif_transpose(source).convert("RGB")
    width, height = size
    background = ImageOps.fit(source, size, method=Image.Resampling.LANCZOS)
    background = background.filter(
        ImageFilter.GaussianBlur(radius=max(14, round(width * 0.055)))
    )
    background = Image.blend(background, Image.new("RGB", size, "#101018"), 0.12)

    foreground = ImageOps.contain(source, size, method=Image.Resampling.LANCZOS)
    x = (width - foreground.width) // 2
    available_y = height - foreground.height
    # Move only the complete foreground frame slightly lower for the cover;
    # never crop it or push any source pixels outside the canvas.
    y = round(available_y * 0.62) if is_thumbnail else available_y // 2
    y = max(0, min(available_y, y))
    background.paste(foreground, (x, y))
    return background


def _save_frame(frame, directory, index, is_cover):
    if is_cover:
        frame.save(directory / "thumbnail_native.png")
        finish_portrait(frame, PORTRAIT).save(
            directory / "thumbnail_scene.png", compress_level=2
        )
    else:
        filename = f"{index:02}.png"
        frame.save(directory / f"scene_native_{filename}")
        finish_portrait(frame, PORTRAIT).save(
            directory / filename, compress_level=2
        )


def _apply_scene_title(image_path, title_rows, index):
    """Reuse the exact thumbnail brush renderer on a scene frame; keep it in the upper zone."""
    from .overlays import banner_y, hook_image, prepare_type
    from PIL import Image
    prepare_type()
    panel = hook_image(title_rows)
    with Image.open(image_path) as source:
        frame = source.convert("RGBA")
    x = (frame.width - panel.width) // 2
    y = max(0, min(frame.height-panel.height, banner_y({})))
    frame.alpha_composite(panel, (x, y))
    frame.convert("RGB").save(image_path, compress_level=2)
    audit("scene_title_overlay", scene=index, design="existing_thumbnail_yellow_brush",
          placement="upper", x=x, y=y, panel_size=list(panel.size))
    panel.close()
    frame.close()


def generate(scenes, output):
    """Re-edit six visual_ref source frames and the original-based thumbnail only."""
    directory = Path(output)
    story_scenes = list(scenes or [])
    if len(story_scenes) != 6:
        raise RuntimeError(
            f"Expected six narration-aligned scene prompts, got {len(story_scenes)}"
        )
    directory.mkdir(parents=True, exist_ok=True)

    frames = _load_source_frames(directory)
    cover_data = artifact_read("scene_visual.json", {}) or {}
    title_rows = [str(line).strip() for line in
                  (cover_data.get("lettering_top"), cover_data.get("lettering_badge"))
                  if str(line or "").strip()]
    if not title_rows:
        raise RuntimeError("Thumbnail banner text is missing; cannot apply the shared title design")
    cover_shot = cover_data.get("shot") or {}
    cover_ref = cover_shot.get("visual_ref") or cover_data.get("cover_visual_ref") or "original"
    all_scenes = story_scenes + [dict(cover_shot, visual_ref=cover_ref)]

    audit(
        "source_scene_frames",
        reference_used=True,
        generation="disabled",
        mode="source_reedit_only",
        available_refs=sorted(frames),
        frame_count=6,
        cover_reference=cover_ref,
    )

    for index, shot in enumerate(all_scenes, 1):
        is_cover = index > len(story_scenes)
        stage = "thumbnail" if is_cover else f"scene_{index}"
        requested_ref = "original" if is_cover else shot.get("visual_ref")
        selected_ref, (source, analysis, filename), resolution = _select_reference(
            requested_ref, frames
        )
        try:
            frame = _portrait_reedit(source, is_thumbnail=is_cover, size=NATIVE)
            if frame.size != NATIVE:
                raise RuntimeError(f"Unexpected portrait canvas: {frame.size}")
            _save_frame(frame, directory, index, is_cover)
            if not is_cover:
                _apply_scene_title(directory / f"{index:02}.png", title_rows, index)
            audit(
                "sd_result",
                stage=stage,
                status="source_reedited",
                model=None,
                mode="source_reedit_only",
                generation="disabled",
                reference_used=True,
                requested_visual_ref=requested_ref,
                selected_visual_ref=selected_ref,
                source_file=filename,
                reference_resolution=resolution,
                source_size=list(source.size),
                source_text_objects=len(analysis.get("text_objects") or []),
                source_visual_objects=len(analysis.get("visual_objects") or []),
                native_size=list(frame.size),
                character_pixels="preserved_from_source",
            )
            log(
                f"IMAGE | {stage} | source re-edit only | "
                f"ref={selected_ref} | {filename} | {frame.size}"
            )
        finally:
            source.close()

    expected = [directory / f"{index:02}.png" for index in range(1, 7)]
    if not all(path.is_file() for path in expected) or not (
        directory / "thumbnail_scene.png"
    ).is_file():
        raise RuntimeError(
            "Source re-edit verification failed: expected thumbnail plus six scene images"
        )
    audit(
        "source_reedit_verified",
        generation="disabled",
        reference_used=True,
        outputs=[f"{index:02}.png" for index in range(1, 7)]
        + ["thumbnail_scene.png"],
    )
    log("OUTPUT | verified source-reedited thumbnail_scene.png + 01.png-06.png")


if __name__ == "__main__":
    root = Path(".")
    data = artifact_read("video_plan.json", {})
    generate(data["plan"]["scenes"], root)
