"""Generate six narration-guided scene images plus one independent thumbnail."""
import gc
import json
import re
import time
from pathlib import Path


SD_MODEL = "Tongyi-MAI/Z-Image-Turbo"
from .images import finish_portrait, memory_snapshot
from .progress import audit, log, activity, artifact_read

NATIVE = (432, 768)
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
    subject_guard = ("main subject fully visible, centered, unobstructed, not cropped; " 
                    "every visible character has a complete head and face in frame; " 
                    "preserve observed hair and headwear; never render a headless character")
    fragments = [subject or identity, style, shot.get("framing"), subject_guard, v.get("environment"),
                 shared_environment, v.get("lighting"), v.get("materials"),
                 v.get("geometry_style"), v.get("rendering_style"), v.get("colors"),
                 v.get("effects")]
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


from .model_workers import prepare, pipeline as load_pipeline


def _load_json_safe(name):
    try:
        value = artifact_read(name, {})
    except Exception as exc:
        log(f"Optional artifact {name}: {type(exc).__name__}")
        return {}
    return value if isinstance(value, dict) else {}


def _emergency_background():
    """Create a plain native-size recovery frame when no earlier cut succeeded."""
    from PIL import Image
    image = Image.new("RGB", NATIVE)
    pixels = image.load()
    top = (24, 31, 48)
    bottom = (8, 12, 22)
    for y in range(NATIVE[1]):
        ratio = y / max(1, NATIVE[1] - 1)
        color = tuple(round(top[c] * (1 - ratio) + bottom[c] * ratio) for c in range(3))
        for x in range(NATIVE[0]):
            pixels[x, y] = color
    return image


def _save_frame(frame, directory, index, is_cover):
    if is_cover:
        frame.save(directory / "thumbnail_native.png")
        finish_portrait(frame).save(directory / "thumbnail_scene.png", compress_level=2)
    else:
        filename = f"{index:02}.png"
        frame.save(directory / f"scene_native_{filename}")
        finish_portrait(frame).save(directory / filename, compress_level=2)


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
    directory.mkdir(parents=True, exist_ok=True)
    audit("source_scene_frames", reference_used=False, generation="text2img",
          frames=[], cover_separate=True)
    with activity("Z-Image / prompt expansion and text encoding"):
        prompts, embeds = prepare([redraw_prompt(s) for s in all_scenes], directory,
                                  _load_json_safe("interest_analysis.json"),
                                  _load_json_safe("creative_visuals.json"),
                                  _load_json_safe("creative_story.json"))
    try:
        record = json.loads((directory / "z_image_prompts.json").read_text(encoding="utf-8"))
        if not isinstance(record, dict):
            record = {}
    except (OSError, ValueError):
        record = {}
    missing = record.get("fallback_keys")
    audit("prompt_batch", fallback_used=record.get("fallback_used"), fallback_keys=missing)
    pipe = generator = None
    result = frame = None
    embeds = None
    try:
        with activity("Z-Image / loading generation model"):
            pipe, generator = load_pipeline()
        log("ENGINE | Z-Image-Turbo ready | generation stage")
        last_good_frame = None
        for index, shot in enumerate(all_scenes, 1):
            is_cover = index > len(story_scenes)
            seed = 7001 if is_cover else 42 + index
            prompt = prompts[index-1]
            stage = "thumbnail" if is_cover else f"scene_{index}"
            started = time.monotonic()
            try:
                audit("sd_request", stage=stage, model=SD_MODEL, mode="text2img", seed=seed,
                      effective_prompt=prompt, reference_used=False,
                      fallback_used=stage in missing if isinstance(missing, list) else None,
                      width=NATIVE[0], height=NATIVE[1],
                      steps=STEPS, guidance_scale=0.0, independent_cover=is_cover)
                log(f"IMAGE | {stage} | generating | seed={seed} | {NATIVE[0]}x{NATIVE[1]}")
                with activity(f"Z-Image / {stage}"):
                    result = pipe(prompt_embeds=[embeds[index-1].to(dtype=pipe.transformer.dtype)],
                                  width=NATIVE[0], height=NATIVE[1],
                                  num_inference_steps=STEPS, guidance_scale=0.0, generator=generator(seed))
                if getattr(result, "nsfw_content_detected", None) and any(result.nsfw_content_detected):
                    raise RuntimeError(f"Image safety filter rejected {stage}")
                frame = result.images[0]
                if frame.size != NATIVE:
                    raise RuntimeError(f"{stage} expected native {NATIVE}, got {frame.size}")
                _save_frame(frame, directory, index, is_cover)
                last_good_frame = frame.copy()
                seconds = round(time.monotonic()-started, 2)
                audit("sd_result", stage=stage, status="generated", native_size=list(frame.size),
                      seconds=seconds, **memory_snapshot())
                log(f"IMAGES | {stage} | text2img | {frame.size} | {seconds}s")
            except Exception as exc:
                log(f"WARN | {stage} generation failed | {type(exc).__name__}: {str(exc)[:240]}")
                if last_good_frame is not None:
                    recovery = last_good_frame.copy()
                    recovery_source = "previous_successful_cut"
                else:
                    recovery = _emergency_background()
                    recovery_source = "emergency_background"
                _save_frame(recovery, directory, index, is_cover)
                audit("sd_result", stage=stage, status="recovered",
                      recovery_source=recovery_source, error=type(exc).__name__,
                      native_size=list(recovery.size), seconds=round(time.monotonic()-started, 2))
                log(f"WARN | {stage} | recovered | source={recovery_source}")
                if last_good_frame is None:
                    last_good_frame = recovery.copy()
                del recovery
            finally:
                if result is not None:
                    del result
                    result = None
                if frame is not None:
                    del frame
                    frame = None
    finally:
        if result is not None:
            del result
        if frame is not None:
            del frame
        if pipe is not None:
            del pipe
        if generator is not None:
            del generator
        if embeds is not None:
            del embeds
        gc.collect()
        log("ENGINE | Z-Image-Turbo released | generation stage complete")
    expected = [directory / f"{index:02d}.png" for index in range(1, 7)]
    if not all(path.is_file() for path in expected) or not (directory / "thumbnail_scene.png").is_file():
        raise RuntimeError("Image output verification failed: expected thumbnail plus six scene images")
    log("OUTPUT | verified thumbnail_scene.png + 01.png-06.png")


if __name__ == "__main__":
    root = Path(".")
    data = artifact_read("video_plan.json", {})
    generate(data["plan"]["scenes"], root)
