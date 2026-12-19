"""Collect a source thumbnail, generate a titled vertical thumbnail, and compare."""
import json
import os
from io import BytesIO
from pathlib import Path
import re
import sys
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFont, ImageOps

from .progress import log

OUT = Path("output")
SIZE = (1080, 1920)


def title_stage():
    from .plan import TITLE, clean_prose, generate, related
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    original = str(source.get("title") or "Untitled").strip()
    title = original
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            raw = generate(os.environ.get("SHORTS_TITLE_PROMPT") or TITLE,
                           {"title": original}, 64)
            candidate = clean_prose(raw.splitlines()[0].strip('" ')) if raw else ""
            if candidate and related(candidate, original):
                title = candidate
        except Exception as exc:
            log(f"WARN | title generation | {type(exc).__name__}; using source title")
    (OUT / "thumbnail_title.json").write_text(json.dumps(
        {"original_title": original, "new_title": title}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"TITLE | {title}")


def download_source(source):
    urls = [source.get("thumbnail_url")]
    video_id = source.get("video_id", "")
    if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        urls.append(f"https://i.ytimg.com/vi/{video_id}/hqdefault.jpg")
    for url in dict.fromkeys(u for u in urls if u):
        try:
            request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urlopen(request, timeout=30) as response:
                data = response.read(12_000_001)
            if len(data) > 12_000_000:
                raise ValueError("thumbnail too large")
            with Image.open(BytesIO(data)) as image:
                original = image.convert("RGB")
            original.save(OUT / "original_thumbnail.png")
            log(f"THUMBNAIL | original ready | {original.width}x{original.height}")
            return original
        except (OSError, ValueError) as exc:
            log(f"WARN | original thumbnail download | {type(exc).__name__}")
    log("WARN | original thumbnail unavailable")
    return None


def font(size):
    return ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", size)


def wrap(draw, text, face, width):
    lines, line = [], ""
    for word in text.split():
        candidate = (line + " " + word).strip()
        if line and draw.textlength(candidate, font=face) > width:
            lines.append(line)
            line = word
        else:
            line = candidate
    if line:
        lines.append(line)
    return lines


def add_title(background, title):
    canvas = background.convert("RGBA")
    shade = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(shade)
    for y in range(950, 1920):
        alpha = round(220 * min(1, (y - 950) / 440))
        draw.line((0, y, 1080, y), fill=(0, 0, 0, alpha))
    canvas = Image.alpha_composite(canvas, shade)
    draw = ImageDraw.Draw(canvas)
    title = title.upper()
    for size in range(100, 29, -2):
        face = font(size)
        lines = wrap(draw, title, face, 900)
        if len(lines) <= 4 and all(draw.textlength(line, font=face) <= 900 for line in lines):
            break
    line_height = round(size * 1.22)
    y = min(1500, 1720 - len(lines) * line_height)
    for index, line in enumerate(lines):
        color = "#FFD60A" if index == 0 else "#FFFFFF"
        draw.text((540, y + index * line_height), line, font=face, anchor="mt",
                  fill=color, stroke_width=3, stroke_fill="#101010")
    return canvas.convert("RGB")


def generate_background(title, original):
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
    from .assets import SD_MODEL
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = os.environ.get("SD_MODEL", SD_MODEL)
    prompt = (f"Vertical cinematic editorial image of {title}, striking central subject, "
              "clear silhouette, dramatic lighting, detailed environment, no text or lettering")
    options = {"torch_dtype": dtype, "use_safetensors": True}
    generator = torch.Generator(device=device).manual_seed(42)
    if original is not None:
        pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(model, **options).to(device)
        reference = ImageOps.fit(original, (576, 1024), method=Image.Resampling.LANCZOS)
        result = pipeline(prompt=prompt, image=reference, strength=0.5, num_inference_steps=2,
                          guidance_scale=0.0, generator=generator).images[0]
    else:
        pipeline = StableDiffusionPipeline.from_pretrained(
            model, requires_safety_checker=False, **options).to(device)
        result = pipeline(prompt=prompt, width=576, height=1024, num_inference_steps=1,
                          guidance_scale=0.0, generator=generator).images[0]
    return result.resize(SIZE, Image.Resampling.LANCZOS)


def comparison(original, generated, titles):
    board = Image.new("RGB", (1600, 1120), "#181B20")
    draw = ImageDraw.Draw(board)
    draw.text((45, 24), "THUMBNAIL COMPARISON", font=font(37), fill="white")
    draw.text((45, 90), "ORIGINAL / YOUTUBE", font=font(24), fill="#B8C4D4")
    draw.text((840, 90), "NEW / 9:16", font=font(24), fill="#FFD60A")
    if original:
        preview = ImageOps.contain(original, (740, 760), Image.Resampling.LANCZOS)
        board.paste(preview, (45 + (740-preview.width)//2, 135 + (760-preview.height)//2))
    else:
        draw.text((75, 420), "Original unavailable", font=font(30), fill="white")
    preview = ImageOps.contain(generated, (740, 760), Image.Resampling.LANCZOS)
    board.paste(preview, (840 + (740-preview.width)//2, 135 + (760-preview.height)//2))
    for x, value in [(45, titles["original_title"]), (840, titles["new_title"])]:
        lines = wrap(draw, value, font(26), 735)
        for i, line in enumerate(lines[:4]):
            draw.text((x, 920 + i*34), line, font=font(26), fill="white")
    board.save(OUT / "thumbnail_comparison.png")


def render_stage():
    titles = json.loads((OUT / "thumbnail_title.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    original = download_source(source)
    try:
        background = generate_background(titles["new_title"], original)
        log("THUMBNAIL | SD-Turbo background ready")
    except Exception as exc:
        log(f"WARN | thumbnail AI unavailable | {type(exc).__name__}")
        if original is None:
            raise
        background = ImageOps.fit(original, SIZE, method=Image.Resampling.LANCZOS)
        log("WARN | using cropped original as background")
    generated = add_title(background, titles["new_title"])
    generated.save(OUT / "new_thumbnail.png")
    comparison(original, generated, titles)
    log("OUTPUT | new_thumbnail.png | thumbnail_comparison.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["title"]:
        title_stage()
    elif sys.argv[1:] == ["render"]:
        render_stage()
    else:
        raise SystemExit("Usage: python -m shorts.thumbnail_review title|render")
