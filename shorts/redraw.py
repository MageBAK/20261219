"""Redraw each source-guided shot once, then exit before speech and encoding."""
import json
import re
import time
from pathlib import Path

from PIL import Image

from .assets import SD_MODEL
from .images import finish_portrait, memory_snapshot
from .progress import audit, log
from .source_reframe import create_scene_frames

NATIVE = (512, 896)
STRENGTH = 0.58
STEPS = 4


def redraw_prompt(shot, tokenizer=None):
    """Prioritize the selected frame's subject. Keep speech, OCR and metadata out of CLIP."""
    v = shot.get("visual") or {}
    subject = v.get("subject", "")
    medium = v.get("art_medium", "")
    if re.search(r"\b(?:monster|kaiju|dragon|dinosaur|reptile|reptilian)\b", subject, re.I):
        style = "cinematic 3D monster movie render, dramatic volumetric lighting"
        if re.search(r"\b(?:scaly|scales|reptile|reptilian)\b", subject, re.I):
            style += ", detailed scales"
    else:
        style = medium or "cinematic composition"
    fragments = [subject, v.get("environment"), style, v.get("lighting"), v.get("materials"),
                 v.get("geometry_style"), v.get("rendering_style"), v.get("colors"),
                 v.get("effects"), shot.get("framing")]
    tail = "fine surface textures, sharp focus, no text, no watermark"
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
    directory = Path(output) / "video_images"
    native = directory / "native"
    native.mkdir(parents=True, exist_ok=True)
    guides = create_scene_frames(output, directory / "guides", count=len(scenes),
                                 scene_specs=scenes, size=NATIVE)
    audit("source_scene_frames", reference_used=True, generation="img2img", frames=guides)
    pipe, generator = load_pipeline()
    for index, (shot, record) in enumerate(zip(scenes, guides, strict=True), 1):
        seed = 42 + index
        prompt = redraw_prompt(shot, pipe.tokenizer)
        stage = f"scene_{index}"
        with Image.open(record["path"]) as source:
            guide = source.convert("RGB")
        audit("sd_request", stage=stage, model=SD_MODEL, mode="img2img", seed=seed,
              effective_prompt=prompt, reference_used=True, reference_info=record,
              width=guide.width, height=guide.height, strength=STRENGTH, steps=STEPS,
              guidance_scale=0.0)
        started = time.monotonic()
        result = pipe(prompt=prompt, image=guide, strength=STRENGTH,
                      num_inference_steps=STEPS, guidance_scale=0.0, generator=generator(seed))
        if getattr(result, "nsfw_content_detected", None) and any(result.nsfw_content_detected):
            raise RuntimeError(f"Image safety filter rejected {stage}")
        frame = result.images[0]
        if frame.size != NATIVE:
            raise RuntimeError(f"{stage} expected native {NATIVE}, got {frame.size}")
        filename = f"{index:02}.png"
        frame.save(native / filename)
        # 512:896 is 4:7. Fit to 9:16 without stretching or blending back any source pixels.
        finish_portrait(frame).save(directory / filename, compress_level=2)
        seconds = round(time.monotonic()-started, 2)
        audit("sd_result", stage=stage, native_size=list(frame.size), seconds=seconds,
              **memory_snapshot())
        log(f"IMAGES | {stage} | {record['source']} | {frame.size} | {seconds}s")


if __name__ == "__main__":
    root = Path("output")
    data = json.loads((root / "video_plan.json").read_text(encoding="utf-8"))
    generate(data["plan"]["scenes"], root)
