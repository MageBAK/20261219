"""Generate one vertical image per narrated scene."""
import os
from pathlib import Path

from .assets import SD_MODEL
from .styles import NEGATIVE, style, WIDTH, HEIGHT
from .progress import log, activity, audit


def grow_state(before, after, sigma_from, sigma_to, detail_noise, ops):
    """Subdivide a latent grid by two without magnifying the noise along with it."""
    # Reconstruct the Euler prediction at the second update, with zero churn.
    eps = (before - after) / (sigma_from - sigma_to)
    estimate = after - sigma_to * eps
    signal = ops.interpolate(estimate, scale_factor=2, mode="bicubic", align_corners=False)
    # The estimate already carries the layout. Re-noise it independently at the
    # next Euler level instead of repeating a residual across each 2x2 block.
    return signal + sigma_to * detail_noise


def portrait_options(pipeline, width, height, steps, generator):
    """Keep the ordinary one-grid call for other sizes, schedules and models."""
    plain = dict(width=width, height=height)
    if (os.environ.get("SD_PROGRESSIVE_GRID", "0") != "1"
            or steps != 4 or width % 16 or height % 16 or width < 720
            or type(pipeline.scheduler).__name__ != "EulerDiscreteScheduler"):
        return plain
    saved = None

    def expand(pipe, index, timestep, state):
        nonlocal saved
        if index == 0:
            saved = state["latents"].clone()
        elif index == 1:
            import torch
            z = state["latents"]
            shape = (*z.shape[:2], z.shape[2] * 2, z.shape[3] * 2)
            noise = torch.randn(shape, generator=generator, device=z.device, dtype=z.dtype)
            levels = pipe.scheduler.sigmas
            state["latents"] = grow_state(saved, z, float(levels[1]), float(levels[2]),
                                          noise, torch.nn.functional)
            saved = None
        return state

    return dict(width=width // 2, height=height // 2, callback_on_step_end=expand)


def memory_snapshot():
    """Measure real runner peak RSS and available RAM; do not assume a larger render is free."""
    import resource
    peak_mib = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    available_mib = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                available_mib = round(int(line.split()[1]) / 1024, 1)
                break
    except OSError:
        pass
    return {"peak_rss_mib": peak_mib, "available_ram_mib": available_mib}


def finish_portrait(image, size=(WIDTH, HEIGHT)):
    """Preserve the full native 9:16 composition and sharpen once, before overlays."""
    from PIL import Image, ImageFilter, ImageOps

    if image.size == size:
        return image.copy()
    with ImageOps.fit(image, size, method=Image.Resampling.LANCZOS) as scaled:
        return scaled.filter(ImageFilter.UnsharpMask(radius=1.5, percent=85, threshold=4))


def fallback_images(directory, plan):
    from PIL import Image, ImageDraw
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    for i, _ in enumerate(plan["scenes"], 1):
        path = directory / f"{i:02d}.png"
        if path.exists():
            continue
        log(f"WARNING | scene {i} | creating abstract fallback")
        image = Image.new("RGB", (WIDTH, HEIGHT))
        draw = ImageDraw.Draw(image)
        for y in range(HEIGHT):
            t = y / HEIGHT
            draw.line((0, y, WIDTH, y), fill=(int(18+24*t), int(32+36*t), int(52+45*t)))
        x, y = int(WIDTH * (0.3 + 0.06 * (i % 5))), int(HEIGHT * 0.36)
        draw.ellipse((x-180, y-180, x+180, y+180), fill=(65, 111, 149))
        draw.ellipse((x-120, y-120, x+120, y+120), fill=(91, 146, 175))
        image.save(path)
        image.close()


def shot_prompt(plan, scene, tokenizer=None):
    """Use a common observed physical profile; legacy plans remain renderable."""
    if "visual" in scene:
        from .four_shots import image_prompt
        return image_prompt(scene, tokenizer)
    if plan.get("visual_profile"):
        from .universal import build_universal_sd_prompt
        return build_universal_sd_prompt(plan["visual_profile"], scene["prompt"], scene.get("framing", ""),
                                         scene.get("focus", "subject"), tokenizer,
                                         shot_subject=scene.get("shot_subject", ""),
                                         shot_background=scene.get("shot_background", ""))
    style_cue = plan["rendering_style"].split(",")[0]
    parts = (scene.get("subject") or plan["subject"], scene["prompt"], scene["framing"], plan["setting"], style_cue)
    return ", ".join(part.strip(" ,.") for part in parts if part)


def generate_images(plan, directory, category=None, strict=False):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        import torch
        from diffusers import StableDiffusionPipeline

        device = "cuda" if torch.cuda.is_available() else "cpu"
        dtype = torch.float16 if device == "cuda" else torch.float32
        model = os.environ.get("SD_MODEL", SD_MODEL)
        config = {"requires_safety_checker": False, "use_safetensors": True} if model == SD_MODEL else {}
        image_width = int(os.environ.get("SD_WIDTH", "720"))
        image_height = int(os.environ.get("SD_HEIGHT", "1280"))
        steps = int(os.environ.get("SD_STEPS", "4"))
        log(f"MODEL | SD-Turbo | device={device} | native={image_width}x{image_height} | output={WIDTH}x{HEIGHT} | steps={steps}")
        with activity("SD-Turbo / loading model"):
            pipeline = StableDiffusionPipeline.from_pretrained(model, torch_dtype=dtype, **config).to(device)
        pipeline.set_progress_bar_config(disable=True)
        # PyTorch SDPA already uses memory-efficient attention on supported versions.
        # Keep slicing available for low-memory machines via SD_ATTENTION_SLICING=1.
        slicing = os.environ.get("SD_ATTENTION_SLICING", "0") == "1"
        if slicing or not hasattr(torch.nn.functional, "scaled_dot_product_attention"):
            pipeline.enable_attention_slicing()
            log("MODEL | attention slicing enabled")
        else:
            log("MODEL | efficient attention enabled")
        pipeline.enable_vae_tiling()
        lighting = {
            "1": "cinematic warm light", "2": "dramatic street lighting",
            "10": "studio lighting", "15": "warm natural light",
            "17": "stadium lighting", "19": "warm dusk light",
            "20": "cinematic game lighting", "22": "soft natural light",
            "23": "playful studio lighting", "24": "backstage lighting",
            "25": "neutral editorial lighting", "26": "soft studio lighting",
            "27": "clear demonstration lighting", "28": "cool technical lighting",
            "29": "muted daylight",
        }.get(str(category), "natural lighting")
        guidance = float(os.environ.get("SD_GUIDANCE_SCALE", "0"))
        for i, scene in enumerate(plan["scenes"], 1):
            if "visual" in scene or plan.get("subject"):
                prompt = shot_prompt(plan, scene, pipeline.tokenizer)
                seed = 42 + i - 1
            else:
                subject = " ".join(scene["prompt"].split()[:35])
                continuity = " ".join(str(plan.get("visual_bible", "")).split()[:12])
                framing = "clean cinematic game environment, no HUD, no interface" if str(category) == "20" else "clean vertical composition"
                style_cue = str(plan.get("rendering_style") or "")
                prompt = f"{style_cue}, {subject}, {lighting}, clean composition" if style_cue else f"{subject}, {continuity}, {lighting}, {framing}, unmarked surfaces, no signs or lettering"
                seed = 42 + i - 1
            token_count = len(pipeline.tokenizer(prompt, add_special_tokens=True, truncation=False, verbose=False)["input_ids"])
            generator = torch.Generator(device=device).manual_seed(seed)
            grid = dict(width=image_width, height=image_height)
            if model == SD_MODEL and plan.get("visual_profile"):
                grid = portrait_options(pipeline, image_width, image_height, steps, generator)
            audit("video_image", scene=i, prompt=prompt, token_count=token_count, seed=seed, width=image_width,
                  height=image_height, steps=steps, resize="lanczos_unsharp",
                  initial_width=grid["width"], initial_height=grid["height"])
            options = {"negative_prompt": NEGATIVE} if guidance > 1 else {}
            with activity(f"Image / scene {i}/{len(plan['scenes'])}"):
                image = pipeline(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance,
                                 generator=generator, **grid, **options).images[0]
            usage = memory_snapshot()
            audit("image_memory", scene=i, **usage)
            log(f"MEMORY | scene {i} | peak RSS={usage['peak_rss_mib']} MiB | available={usage['available_ram_mib']} MiB")
            if image.size != (image_width, image_height):
                raise RuntimeError(f"Unexpected scene native resolution: {image.size}")
            native = directory / "native"
            native.mkdir(exist_ok=True)
            image.save(native / f"{i:02d}.png", compress_level=2)
            with image, finish_portrait(image) as full_size:
                full_size.save(directory / f"{i:02d}.png", compress_level=2)
    except Exception as exc:
        if strict:
            raise
        detail = " ".join(str(exc).split())[:400]
        log(f"WARNING | image engine unavailable | {type(exc).__name__} | {detail}")
    if not strict:
        fallback_images(directory, plan)
