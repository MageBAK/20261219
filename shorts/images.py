"""Generate native-resolution thumbnail and scene backgrounds."""
import os
from pathlib import Path

from .assets import SD_MODEL
from .styles import NEGATIVE, style
from .progress import log


def thumbnail_prompt(subject, template, bible):
    # Leave a blank prop for exact lettering in the compositor.
    prompt = template["thumbnail"].replace('"{thumbnail_text}"', "blank unlettered surface")
    return (prompt.format(scene_subject=subject) + ", " + bible +
            ", blank sign centered at x 50%, y 48%, wide front-facing surface for later lettering, "
            "no visible text, no watermark")


def generate_images(plan, directory, category=None):
    import torch
    from diffusers import AutoPipelineForText2Image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    log(f"MODEL | SD-Turbo | device={device} | dtype={dtype} | size=1080x1920 | steps=1")
    model = os.environ.get("SD_MODEL", SD_MODEL)
    # The published SD-Turbo config has no safety checker component.
    config = {"requires_safety_checker": False, "use_safetensors": True} if model == SD_MODEL else {}
    pipeline = AutoPipelineForText2Image.from_pretrained(
        model, torch_dtype=dtype, **config
    ).to(device)
    pipeline.set_progress_bar_config(disable=True)
    pipeline.enable_attention_slicing()
    pipeline.enable_vae_tiling()
    pipeline.enable_vae_slicing()
    template = style(category)
    bible = plan["visual_bible"]
    prompts = [thumbnail_prompt(plan["thumbnail"]["prompt"], template, bible)]
    prompts.extend(template["background"].format(scene_subject=scene["prompt"]) +
                   ", " + bible + ", full bleed vertical photographic still"
                   for scene in plan["scenes"])
    guidance = float(os.environ.get("SD_GUIDANCE_SCALE", "0"))
    for index, prompt in enumerate(prompts):
        label = "thumbnail" if index == 0 else f"scene {index}"
        log(f"IMAGE | {index+1}/{len(prompts)} | {label} | generating")
        generator = torch.Generator(device=device).manual_seed(42)
        prompt += ", clean image surface, no watermark, no logo, no UI, no extra subtitles"
        # Negative conditioning is available only when classifier-free guidance is active.
        options = {"negative_prompt": NEGATIVE} if guidance > 1 else {}
        image = pipeline(prompt=prompt, width=1080, height=1920, num_inference_steps=1,
                         guidance_scale=guidance, generator=generator, **options).images[0]
        image.save(directory / f"{index:02d}.png")
        image.close()
        log(f"SAVED | images/{index:02d}.png")
