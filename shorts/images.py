"""Generate one thumbnail and six scene stills using Stable Diffusion Turbo."""
import os
from pathlib import Path

from .plan import image_prompt
from .styles import style

NEGATIVE = "nudity, sexual content, graphic injury, dangerous acts, illustration, cartoon, text, lettering"


def generate_images(plan, directory, category=None):
    import torch
    from diffusers import AutoPipelineForText2Image

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    pipeline = AutoPipelineForText2Image.from_pretrained(
        os.environ.get("SD_MODEL", "stabilityai/sd-turbo"), torch_dtype=dtype
    ).to(device)
    pipeline.set_progress_bar_config(disable=True)
    pipeline.enable_attention_slicing()
    pipeline.enable_vae_tiling()
    pipeline.enable_vae_slicing()
    prompts = [plan["thumbnail"]["prompt"]] + [scene["prompt"] for scene in plan["scenes"]]
    for index, scene in enumerate(prompts):
        generator = torch.Generator(device=device).manual_seed(42)
        # SD-Turbo uses guidance_scale=0 to disable classifier-free guidance.
        # Negative prompts therefore cannot be applied by this pipeline.
        prompt = image_prompt(scene + ", " + style(category), plan["visual_bible"])
        image = pipeline(prompt=prompt, width=1080, height=1920, num_inference_steps=1,
                         guidance_scale=0.0, generator=generator).images[0]
        image.save(directory / f"{index:02d}.png")
