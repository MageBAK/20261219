"""Generate six narration-guided scene images plus one independent thumbnail."""
import json
import re
import time
from pathlib import Path

from PIL import Image

from .assets import SD_MODEL
from .images import finish_portrait, memory_snapshot
from .progress import audit, log, artifact_read
from .source_reframe import create_scene_frames

NATIVE = (640, 1120)
STRENGTH = 0.58
STEPS = 4


def redraw_prompt(shot, tokenizer=None):
    """Prioritize the selected frame's subject. Keep speech, OCR and metadata out of CLIP."""
    v = shot.get("visual") or {}
    subject = v.get("subject", "")
    story_subject = shot.get("story_subject", "")
    story_environment = shot.get("story_environment", "")
    story_style = shot.get("story_style", "")
    medium = v.get("art_medium", "") or story_style
    if re.search(r"\b(?:monster|kaiju|dragon|dinosaur|reptile|reptilian)\b", subject, re.I):
        style = "cinematic 3D monster movie render, dramatic volumetric lighting"
        if re.search(r"\b(?:scaly|scales|reptile|reptilian)\b", subject, re.I):
            style += ", detailed scales"
    else:
        style = medium or "cinematic composition"
    identity = (f"same recurring main subject, consistent appearance: {story_subject}"
                if story_subject else "")
    shared_environment = (f"same story environment: {story_environment}"
                          if story_environment else "")
    # Put the recurring subject and full-frame visibility ahead of optional style details.
    subject_guard = "main subject fully visible, centered, unobstructed, not cropped"
    fragments = [identity, subject, subject_guard, v.get("environment"),
                 shared_environment, style, v.get("lighting"), v.get("materials"),
                 v.get("geometry_style"), v.get("rendering_style"), v.get("colors"),
                 v.get("effects"), shot.get("framing")]
    tail = "complete subject in frame, fine surface textures, sharp focus, no text, no watermark"
    selected = []
    for value in (part.strip() for field in fragments if field for part in field.split(",")):
        if (not value or value in selected or value.lower() in {
                "edges and forms", "surface shading", "lightings", "unknown", "unclear"}):
            continue
        trial = ", ".join([*selected, value, tail])
        if tokenizer:
            ids = tokenizer(trial, add_special_tokens=True, truncation=False, verbose=False)["input_ids"]
            if len(ids) > min(77, tokenizer.model_max_length):
                continue
        selected.append(value)
    return ", ".join([*selected, tail])


def load_pipeline():
    import torch
    # source-frame analysis may already have initialized PyTorch's inter-op pool.
    # Do not call set_num_interop_threads() again after parallel work has started.
    torch.set_num_threads(4)
    from diffusers import StableDiffusionImg2ImgPipeline
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipe = StableDiffusionImg2ImgPipeline.from_pretrained(
        SD_MODEL, torch_dtype=dtype, use_safetensors=True).to(device)
    pipe.set_progress_bar_config(disable=True)
    pipe.enable_vae_tiling()
    log(f"MODEL | {SD_MODEL} Img2Img | {device} | {NATIVE} | strength={STRENGTH}")
    return pipe, lambda seed: torch.Generator(device=device).manual_seed(seed)


def generate(scenes, output):
    """Generate six independent story shots plus one separately seeded cover frame."""
    directory = Path(output)
    story_scenes = list(scenes)
    if len(story_scenes) != 6:
        raise RuntimeError(f"Expected six narration-aligned scene prompts, got {len(story_scenes)}")
    cover_data = artifact_read("scene_visual.json", {})
    cover = dict(cover_data.get("shot") or {})
    if not cover:
        raise RuntimeError("Independent thumbnail plan is missing scene_visual.json shot")
    cover_profile = cover_data.get("visual_profile") or {}
    cover["story_subject"] = cover_profile.get("character_appearance", "")
    cover["story_environment"] = cover_profile.get("environment", "")
    cover["story_style"] = cover_profile.get("art_medium", "")
    cover["framing"] = (
        "wide composition, distinct cover camera angle, centered visible subject, "
        "clean upper title-safe space, crisp cinematic detail"
    )
    all_scenes = story_scenes + [cover]
    guides = create_scene_frames(output, directory, count=len(all_scenes),
                                 scene_specs=all_scenes, size=NATIVE)
    audit("source_scene_frames", reference_used=True, generation="img2img",
          frames=guides, cover_separate=True)
    pipe, generator = load_pipeline()
    for index, (shot, record) in enumerate(zip(all_scenes, guides, strict=True), 1):
        is_cover = index > len(story_scenes)
        seed = 7001 if is_cover else 42 + index
        prompt = redraw_prompt(shot, pipe.tokenizer)
        if is_cover:
            prompt = ", ".join((prompt,
                "distinct cover composition, subject sharply focused, expressive face and fine fur or surface detail, "
                "strong crisp edges, high microcontrast, upper-center negative space for title brushstroke"))
        stage = "thumbnail" if is_cover else f"scene_{index}"
        with Image.open(record["path"]) as source:
            guide = source.convert("RGB")
        audit("sd_request", stage=stage, model=SD_MODEL, mode="img2img", seed=seed,
              effective_prompt=prompt, reference_used=True, reference_info=record,
              width=guide.width, height=guide.height, strength=STRENGTH,
              steps=STEPS, guidance_scale=0.0, independent_cover=is_cover)
        started = time.monotonic()
        result = pipe(prompt=prompt, image=guide, strength=STRENGTH,
                      num_inference_steps=STEPS, guidance_scale=0.0, generator=generator(seed))
        if getattr(result, "nsfw_content_detected", None) and any(result.nsfw_content_detected):
            raise RuntimeError(f"Image safety filter rejected {stage}")
        frame = result.images[0]
        if frame.size != NATIVE:
            raise RuntimeError(f"{stage} expected native {NATIVE}, got {frame.size}")
        if is_cover:
            frame.save(directory / "thumbnail_native.png")
            finish_portrait(frame).save(directory / "thumbnail_scene.png", compress_level=2)
        else:
            filename = f"{index:02}.png"
            frame.save(directory / f"scene_native_{filename}")
            finish_portrait(frame).save(directory / filename, compress_level=2)
        seconds = round(time.monotonic()-started, 2)
        audit("sd_result", stage=stage, native_size=list(frame.size), seconds=seconds,
              **memory_snapshot())
        log(f"IMAGES | {stage} | {record['source']} | {frame.size} | {seconds}s")
    # Remove the temporary seventh guide artifact; the six scene images remain 01.png–06.png.
    (directory / f"{len(all_scenes):02d}.png").unlink(missing_ok=True)
    expected = [directory / f"{index:02d}.png" for index in range(1, 7)]
    if not all(path.is_file() for path in expected) or not (directory / "thumbnail_scene.png").is_file():
        raise RuntimeError("Image output verification failed: expected thumbnail plus six scene images")
    log("OUTPUT | verified thumbnail_scene.png + 01.png-06.png")


if __name__ == "__main__":
    root = Path(".")
    data = artifact_read("video_plan.json", {})
    generate(data["plan"]["scenes"], root)
