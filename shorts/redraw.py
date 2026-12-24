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
STEPS = 5


def redraw_prompt(shot, tokenizer=None):
    """Build a narration-led scene prompt while retaining source-observed medium and identity."""
    v = shot.get("visual") or {}
    narration = str(shot.get("narration") or "").strip()
    action = str(shot.get("action") or shot.get("emphasis") or "").strip()
    subject = str(v.get("subject") or shot.get("story_subject") or "").strip()
    medium = str(v.get("art_medium") or shot.get("story_style") or "").strip()
    environment = str(shot.get("story_environment") or v.get("environment") or "").strip()
    framing = str(shot.get("framing") or "dynamic medium shot").strip()
    role = str(shot.get("role") or "").casefold()
    camera_by_role = {
        "conclusion_hook": "dynamic three-quarter low-angle medium shot",
        "primary_evidence": "over-the-shoulder action shot",
        "supporting_detail": "tight cinematic close-up with clear subject detail",
        "escalation_detail": "wide dynamic action shot with strong depth",
        "final_conclusion": "heroic low-angle medium-wide shot",
        "subscribe_cta": "direct frontal medium shot with an expressive natural gesture",
    }
    camera_direction = camera_by_role.get(role, "distinct three-quarter cinematic camera angle")
    lighting = str(v.get("lighting") or "").strip()
    materials = str(v.get("materials") or "").strip()
    # The narration beat drives the new staging. Original composition/pose are
    # intentionally omitted; only identity, medium and source-universe cues remain.
    parts = [
        medium,
        f"story beat: {narration}" if narration else "",
        f"depict this action: {action}" if action else "",
        f"recurring character identity: {subject}" if subject else "",
        framing,
        camera_direction,
        f"story-world environment: {environment}" if environment else "",
        lighting,
        materials,
        "new pose and camera composition, distinct from the source capture",
        "vertical 9:16 composition, sharp focus, no text, no logos, no subtitles, zero UI overlays",
    ]
    prompt = ", ".join(" ".join(part.split()) for part in parts if part)
    if tokenizer is not None:
        count = len(tokenizer(prompt, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
        if count > 512:
            raise ValueError(f"Stage-04 prompt exceeds 512 tokens: {count}")
    return prompt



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


def _apply_scene_title(image_path, title_rows, index):
    """Reuse the thumbnail's exact yellow-brush title design on all six scene images."""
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
    """Generate six independent story shots plus one separately seeded cover frame."""
    directory = Path(output)
    story_scenes = list(scenes)
    if len(story_scenes) != 6:
        raise RuntimeError(f"Expected six narration-aligned scene prompts, got {len(story_scenes)}")
    cover_data = artifact_read("scene_visual.json", {})
    title_rows = [str(line).strip() for line in
                  (cover_data.get("lettering_top"), cover_data.get("lettering_badge"))
                  if str(line or "").strip()]
    if not title_rows:
        raise RuntimeError("Thumbnail banner text is missing; cannot apply shared title design")
    cover = dict(cover_data.get("shot") or {})
    if not cover:
        raise RuntimeError("Independent thumbnail plan is missing scene_visual.json shot")
    cover_profile = cover_data.get("visual_profile") or {}
    cover["story_subject"] = cover_profile.get("character_appearance", "")
    cover["story_environment"] = cover_profile.get("environment", "")
    cover["story_style"] = cover_profile.get("art_medium", "")
    cover["framing"] = (
        "wide composition, distinct cover camera angle, centered visible subject, "
        "clean central title-safe space for the existing brush banner, crisp cinematic detail"
    )
    all_scenes = story_scenes + [cover]
    directory.mkdir(parents=True, exist_ok=True)
    audit("source_scene_frames", reference_used=False, generation="Z-Image-Turbo text2img",
          frames=[], cover_separate=True, narration_led_staging=True)
    with activity("Z-Image / prompt validation and text encoding"):
        prompts, embeds = prepare([redraw_prompt(s) for s in all_scenes], directory,
                                  _load_json_safe("interest_analysis.json"),
                                  _load_json_safe("creative_visuals.json"),
                                  _load_json_safe("creative_story.json"))
    # Stage-07 prompt-level checks: every scene must carry its own narration beat,
    # and adjacent prompts must not collapse into near-duplicate compositions.
    from difflib import SequenceMatcher
    scene_prompts = prompts[:6]
    for index, (shot, prompt) in enumerate(zip(story_scenes, scene_prompts), 1):
        narration = " ".join(str(shot.get("narration") or "").split())
        if narration and narration.casefold() not in prompt.casefold():
            raise RuntimeError(f"scene_{index} prompt is not grounded in its narration sentence")
    for index in range(1, len(scene_prompts)):
        similarity = SequenceMatcher(None, scene_prompts[index-1].casefold(),
                                      scene_prompts[index].casefold()).ratio()
        if similarity >= 0.92:
            raise RuntimeError(f"scene_{index} and scene_{index+1} prompts are near-duplicates ({similarity:.3f})")
    audit("scene_prompt_quality", narration_alignment="passed", scene_diversity="passed",
          similarity_threshold=0.92, prompt_count=len(scene_prompts))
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
    try:
        with activity("Z-Image / loading generation model"):
            pipe, generator = load_pipeline()
        log("ENGINE | Z-Image-Turbo ready | generation stage")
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
                if not is_cover:
                    _apply_scene_title(directory / f"{index:02d}.png", title_rows, index)
                seconds = round(time.monotonic()-started, 2)
                audit("sd_result", stage=stage, status="generated", native_size=list(frame.size),
                      seconds=seconds, **memory_snapshot())
                log(f"IMAGES | {stage} | text2img | {frame.size} | {seconds}s")
            except Exception as exc:
                raise RuntimeError(f"{stage} generation failed: {exc}") from exc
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
    cover_path = directory / "thumbnail_scene.png"
    if not all(path.is_file() for path in expected) or not cover_path.is_file():
        raise RuntimeError("Image output verification failed: expected thumbnail plus six scene images")
    from .quality_review import assess
    quality = {}
    for path in [*expected, cover_path]:
        from PIL import Image
        with Image.open(path) as image:
            metrics = assess(image.convert("RGB"))
        quality[path.name] = metrics
        audit("generated_image_quality", image=path.name, **metrics)
        if metrics["issues"]:
            raise RuntimeError(f"{path.name} failed image quality checks: {metrics['issues']}")
    audit("generated_image_set_quality", status="passed", outputs=list(quality))
    log("OUTPUT | verified Z-Image thumbnail_scene.png + 01.png-06.png | quality checks passed")


if __name__ == "__main__":
    root = Path(".")
    data = artifact_read("video_plan.json", {})
    generate(data["plan"]["scenes"], root)
