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
    plan_scene_images(source, title)


def plan_scene_images(source, title):
    from .plan import NARRATION, generate, usable_narration, fallback_narration, read_object
    from .timing import scene_segments
    narration = ""
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            raw = generate(os.environ.get("SHORTS_NARRATION_PROMPT") or NARRATION,
                           {"title": title, "description": source.get("description", "")[:1500]},
                           640, partial=True)
            narration = usable_narration(raw)
        except Exception as exc:
            log(f"WARN | narration | {type(exc).__name__}")
    fallback = fallback_narration(source)
    if not narration or len(narration.split()) < len(fallback.split()):
        narration = fallback
    log(f"NARRATION | {len(narration.split())} words | target 150–170")
    if len(narration.split()) < 110:
        log("WARN | narration may be shorter than 30 seconds at fast TTS speed")
    lines = [segment["text"] for segment in scene_segments(narration, 6)]
    prompts = [f"{title}. {line}. {'Before' if i % 2 == 0 else 'After'} the matching reference moment; "
               "show a distinct cinematic action and framing, without lettering."
               for i, line in enumerate(lines)]
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            raw = generate(
                "Return a JSON object with a scenes array of exactly six short visual prompts. "
                "Follow the six narration lines in order. Scenes 1 and 2 occur before and after "
                "reference capture 1, scenes 3 and 4 around capture 2, scenes 5 and 6 around capture 3. "
                "Describe visible subjects, actions, setting and framing. Maintain visual continuity. "
                "Use only supplied facts. No text, logos or captions.",
                {"title": title, "description": narration[:3000], "scene_lines": lines}, 640)
            obj = read_object(raw)
            values = obj.get("scenes", [])
            if isinstance(values, list) and len(values) == 6:
                for i, value in enumerate(values):
                    if isinstance(value, dict):
                        value = value.get("prompt")
                    if isinstance(value, str) and value.strip():
                        prompts[i] = value.strip()
        except Exception as exc:
            log(f"WARN | scene prompts | {type(exc).__name__}")
    scenes = [{"number": i+1, "reference_capture": i//2+1,
               "position": "before" if i % 2 == 0 else "after",
               "narration": lines[i], "prompt": prompts[i]} for i in range(6)]
    (OUT / "scene_plan.json").write_text(json.dumps(
        {"narration": narration, "scenes": scenes}, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"SCENES | narration {len(narration.split())} words | six images planned")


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


def thumbnail_text(title):
    parts = re.split(r"\s+[—–-]\s+", title, maxsplit=1)
    if len(parts) > 1 and re.search(r"\bexpansion\b", title, re.I):
        return " ".join((parts[0] + " Expansion").split()[:5])
    return " ".join(parts[0].split()[:5])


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
    for y in range(1000, 1520):
        alpha = round(90 * max(0, 1 - abs(y - 1260) / 260))
        draw.line((0, y, 1080, y), fill=(0, 0, 0, alpha))
    canvas = Image.alpha_composite(canvas, shade)
    draw = ImageDraw.Draw(canvas)
    words = thumbnail_text(title).upper()
    for size in range(100, 39, -2):
        face = font(size)
        lines = wrap(draw, words, face, 900)
        if len(lines) <= 2 and all(draw.textlength(line, font=face) <= 900 for line in lines):
            break
    line_height = round(size * 1.18)
    y = round(1920 * 0.65) - len(lines) * line_height // 2
    for index, line in enumerate(lines):
        color = "#FFD60A" if index == len(lines)-1 else "#FFFFFF"
        draw.text((540, y + index * line_height), line, font=face, anchor="mt",
                  fill=color, stroke_width=4, stroke_fill="#151515")
    return canvas.convert("RGB")


PIPELINES = {}


def generate_background(title, original, scene=0):
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
    from .assets import SD_MODEL
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = os.environ.get("SD_MODEL", SD_MODEL)
    prompt = (f"Vertical cinematic {'scene' if scene else 'editorial image'} of {title}, "
              "clear central subject, dramatic lighting, detailed environment, "
              "clean unmarked surfaces, no text or lettering")
    options = {"torch_dtype": dtype, "use_safetensors": True}
    generator = torch.Generator(device=device).manual_seed(42 + int(scene))
    key = (model, device, original is not None)
    if key not in PIPELINES:
        if original is not None:
            PIPELINES[key] = StableDiffusionImg2ImgPipeline.from_pretrained(model, **options).to(device)
        else:
            PIPELINES[key] = StableDiffusionPipeline.from_pretrained(
                model, requires_safety_checker=False, **options).to(device)
        PIPELINES[key].set_progress_bar_config(disable=True)
    pipeline = PIPELINES[key]
    if original is not None:
        reference = ImageOps.fit(trim_letterbox(original), (576, 1024), method=Image.Resampling.LANCZOS)
        result = pipeline(prompt=prompt, image=reference, strength=0.75, num_inference_steps=4,
                          guidance_scale=0.0, generator=generator).images[0]
    else:
        result = pipeline(prompt=prompt, width=576, height=1024, num_inference_steps=1,
                          guidance_scale=0.0, generator=generator).images[0]
    return ImageOps.fit(trim_letterbox(result), SIZE, method=Image.Resampling.LANCZOS)


def comparison(original, generated, titles, captures):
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
        label += " / MIDDLE SCENE"
        draw.text((x, 1390), label, font=font(20), fill="#FFD60A")
    board.save(OUT / "thumbnail_comparison.png")


def scene_sequence(original, captures, source, plan):
    directory = OUT / "scene_images"
    directory.mkdir(exist_ok=True)
    by_index = {c["index"]: c["image"] for c in captures}
    frames = []
    for scene in plan["scenes"]:
        number = scene["number"]
        index = scene["reference_capture"]
        reference = by_index.get(index, original)
        try:
            frame = generate_background(scene["prompt"], reference, scene=number)
            label = f"{number} / AI / REF {index if index in by_index else 'ORIGINAL'}"
        except Exception as exc:
            log(f"WARN | scene {number} | {type(exc).__name__}; using reference")
            if reference is None:
                continue
            frame = ImageOps.fit(trim_letterbox(reference), SIZE, method=Image.Resampling.LANCZOS)
            label = f"{number} / REFERENCE FALLBACK"
        frame.save(directory / f"{number:02d}.png")
        frames.append((label, frame))
        log(f"SCENE | {number}/6 | {label}")
    board = Image.new("RGB", (len(frames)*330 + 20, 640), "#181B20")
    draw = ImageDraw.Draw(board)
    for i, (label, image) in enumerate(frames):
        preview = ImageOps.contain(image, (310, 560), Image.Resampling.LANCZOS)
        x = 10 + i*330
        board.paste(preview, (x + (310-preview.width)//2, 12))
        draw.text((x, 590), label, font=font(16), fill="#FFD60A")
    board.save(OUT / "scene_sequence.png")
    log(f"SCENES | {len(frames)} images | scene_sequence.png")


def render_stage():
    titles = json.loads((OUT / "thumbnail_title.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    plan = json.loads((OUT / "scene_plan.json").read_text(encoding="utf-8"))
    original, original_url, base = download_source(source)
    captures = download_captures(base)
    log("REFERENCE | thumbnail uses original only")
    details = {"original_url": original_url, "thumbnail_reference": "original",
               "captures": [{"index": c["index"], "url": c["url"]} for c in captures],
               "capture_timestamps": "YouTube-managed; exact times unknown"}
    (OUT / "thumbnail_sources.json").write_text(json.dumps(details, indent=2), encoding="utf-8")
    try:
        background = generate_background(titles["new_title"], original)
        log("THUMBNAIL | SD-Turbo background ready")
    except Exception as exc:
        log(f"WARN | thumbnail AI unavailable | {type(exc).__name__}")
        if original is None:
            raise
        background = ImageOps.fit(trim_letterbox(original), SIZE, method=Image.Resampling.LANCZOS)
        log("WARN | using cropped original as background")
    generated = add_title(background, titles["new_title"])
    generated.save(OUT / "new_thumbnail.png")
    comparison(original, generated, titles, captures)
    log("OUTPUT | new_thumbnail.png | thumbnail_comparison.png")
    scene_sequence(original, captures, source, plan)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["title"]:
        title_stage()
    elif sys.argv[1:] == ["render"]:
        render_stage()
    else:
        raise SystemExit("Usage: python -m shorts.thumbnail_review title|render")
