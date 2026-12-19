"""Collect a source thumbnail, generate a titled vertical thumbnail, and compare."""
import json
import os
from io import BytesIO
from pathlib import Path
import re
import sys
import subprocess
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
            prompt = (os.environ.get("SHORTS_TITLE_PROMPT") or TITLE) + (
                "\nRewrite the wording substantially. Remove generic trailer labels. "
                "Use a specific curiosity angle supported by the supplied context.")
            raw = generate(prompt, {"title": original, "context": source.get("description", "")[:500]}, 80)
            candidate = clean_prose(raw.splitlines()[0].strip('" ')) if raw else ""
            if candidate and related(candidate, original):
                title = candidate
        except Exception as exc:
            log(f"WARN | title generation | {type(exc).__name__}; using source title")
    if re.sub(r"\W+", "", title.casefold()) == re.sub(r"\W+", "", original.casefold()):
        base = re.split(r"\s+[-–—]\s+", original, maxsplit=1)[0].strip() or original
        if re.search(r"\bexpansion\b", original, re.I):
            title = f"{base} — Inside the New Expansion"
        else:
            title = f"{base} — A Closer Look"
        log("TITLE | source title retained by model or fallback; applied source-based rewrite")
    (OUT / "thumbnail_title.json").write_text(json.dumps(
        {"original_title": original, "new_title": title}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"TITLE | {title}")


def fetch_thumbnail(url):
    request = Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urlopen(request, timeout=15) as response:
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
            if best.width >= 1280 and best.height >= 720:
                break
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


def text_score(image):
    """Count confident OCR words to avoid selecting title cards."""
    try:
        data = BytesIO()
        image.save(data, format="PNG")
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
            input=data.getvalue(), capture_output=True, timeout=15, check=True)
        count = 0
        for line in result.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
            fields = line.split("\t")
            if len(fields) >= 12:
                try:
                    if float(fields[10]) >= 50 and len(re.findall(r"[A-Za-z]", fields[11])) >= 3:
                        count += 1
                except ValueError:
                    pass
        return count
    except (OSError, subprocess.SubprocessError):
        return None


def trim_letterbox(image):
    from PIL import ImageStat
    gray = image.convert("L")
    rows = [ImageStat.Stat(gray.crop((0, y, gray.width, y+1))).mean[0]
            for y in range(gray.height)]
    top, bottom = 0, gray.height
    while top < bottom and rows[top] < 14:
        top += 1
    while bottom > top and rows[bottom-1] < 14:
        bottom -= 1
    if 0 < bottom-top and bottom-top >= gray.height * 0.55:
        return image.crop((0, top, image.width, bottom))
    return image


def select_reference(original, captures):
    from PIL import ImageFilter, ImageStat
    candidates = [(f"capture_{c['index']}", c["image"]) for c in captures]
    if not candidates and original is not None:
        candidates = [("original", original)]
    if not candidates:
        return None, "text-only"
    ranked = []
    for name, image in candidates:
        cleaned = trim_letterbox(image)
        words = text_score(cleaned)
        edges = ImageOps.fit(cleaned, (256, 144)).convert("L").filter(ImageFilter.FIND_EDGES)
        sharpness = ImageStat.Stat(edges).mean[0]
        log(f"REFERENCE | {name} | OCR words={words} | detail={sharpness:.1f}")
        # Prefer images without recognized lettering, then fewer words and more detail.
        ranked.append(((words is None, (words or 0) > 0, words or 0, -sharpness), name, cleaned))
    _, name, image = min(ranked, key=lambda item: item[0])
    return image, name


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
              "clear silhouette, dramatic lighting, detailed environment, clean unmarked surfaces, no text or lettering")
    options = {"torch_dtype": dtype, "use_safetensors": True}
    generator = torch.Generator(device=device).manual_seed(42)
    if original is not None:
        pipeline = StableDiffusionImg2ImgPipeline.from_pretrained(model, **options).to(device)
        reference = ImageOps.fit(original, (576, 1024), method=Image.Resampling.LANCZOS)
        result = pipeline(prompt=prompt, image=reference, strength=0.75, num_inference_steps=4,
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
