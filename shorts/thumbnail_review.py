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


def fetch_thumbnail(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=30) as response:
        data = response.read(20_000_001)
    if len(data) > 20_000_000:
        raise ValueError("thumbnail too large")
    with Image.open(BytesIO(data)) as image:
        result = image.convert("RGB")
    if result.width < 320 or result.height < 180:
        raise ValueError("thumbnail too small")
    return result


def download_source(source):
    video_id = source.get("video_id", "")
    base = (f"https://i.ytimg.com/vi/{video_id}"
            if re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id) else "")
    urls = [source.get("thumbnail_url")]
    if base:
        urls.extend(f"{base}/{name}.jpg" for name in
                    ("maxresdefault", "sddefault", "hqdefault"))
    best, best_url = None, None
    for url in dict.fromkeys(u for u in urls if u):
        try:
            candidate = fetch_thumbnail(url)
            if best is None or candidate.width * candidate.height > best.width * best.height:
                best, best_url = candidate, url
        except (OSError, ValueError) as exc:
            log(f"WARN | source thumbnail | {type(exc).__name__}")
    if best is not None:
        best.save(OUT / "original_thumbnail.png")
        log(f"THUMBNAIL | original ready | {best.width}x{best.height}")
    else:
        log("WARN | original thumbnail unavailable")
    return best, best_url, base


def download_captures(base):
    captures = []
    if not base:
        return captures
    directory = OUT / "captures"
    directory.mkdir(exist_ok=True)
    for index in (1, 2, 3):
        for name in (f"hq{index}", str(index)):
            url = f"{base}/{name}.jpg"
            try:
                image = fetch_thumbnail(url)
                image.save(directory / f"capture_{index}.png")
                captures.append({"index": index, "url": url, "image": image})
                log(f"CAPTURE | {index} | {image.width}x{image.height}")
                break
            except (OSError, ValueError):
                continue
        else:
            log(f"WARN | capture {index} unavailable")
    return captures


def select_reference(original, captures):
    from PIL import ImageChops, ImageFilter, ImageStat
    if not captures:
        return original, "original" if original is not None else "text-only"
    reference = (ImageOps.fit(original, (64, 64)).convert("RGB")
                 if original is not None else None)

    def score(capture):
        image = ImageOps.fit(capture["image"], (256, 144))
        edges = image.convert("L").filter(ImageFilter.FIND_EDGES)
        sharpness = ImageStat.Stat(edges).mean[0]
        distance = 0.0
        if reference is not None:
            small = ImageOps.fit(image, (64, 64))
            distance = sum(ImageStat.Stat(ImageChops.difference(reference, small)).mean) / 3
        return sharpness - 0.25 * distance

    selected = max(captures, key=score)
    return selected["image"], f"capture_{selected['index']}"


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


def comparison(original, generated, titles, captures, selected):
    board = Image.new("RGB", (1600, 1450), "#181B20")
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
    draw.text((45, 1090), "YOUTUBE CAPTURE CANDIDATES", font=font(24), fill="#B8C4D4")
    for position, capture in enumerate(captures):
        x = 45 + position * 510
        preview = ImageOps.contain(capture["image"], (480, 250), Image.Resampling.LANCZOS)
        board.paste(preview, (x + (480-preview.width)//2, 1130))
        label = f"CAPTURE {capture['index']}"
        if selected == f"capture_{capture['index']}":
            label += " / USED"
        draw.text((x, 1390), label, font=font(20), fill="#FFD60A")
    board.save(OUT / "thumbnail_comparison.png")


def render_stage():
    titles = json.loads((OUT / "thumbnail_title.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    original, original_url, base = download_source(source)
    captures = download_captures(base)
    reference, selected = select_reference(original, captures)
    log(f"REFERENCE | {selected}")
    details = {"original_url": original_url, "selected_reference": selected,
               "captures": [{"index": c["index"], "url": c["url"]} for c in captures],
               "capture_timestamps": "YouTube-managed; exact times unknown"}
    (OUT / "thumbnail_sources.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    try:
        background = generate_background(titles["new_title"], reference)
        log("THUMBNAIL | SD-Turbo background ready")
    except Exception as exc:
        log(f"WARN | thumbnail AI unavailable | {type(exc).__name__}")
        if reference is None:
            raise
        background = ImageOps.fit(reference, SIZE, method=Image.Resampling.LANCZOS)
        log("WARN | using cropped reference as background")
    generated = add_title(background, titles["new_title"])
    generated.save(OUT / "new_thumbnail.png")
    comparison(original, generated, titles, captures, selected)
    log("OUTPUT | new_thumbnail.png | thumbnail_comparison.png")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["title"]:
        title_stage()
    elif sys.argv[1:] == ["render"]:
        render_stage()
    else:
        raise SystemExit("Usage: python -m shorts.thumbnail_review title|render")
