"""Reuse original YouTube imagery as polished 9:16 assets; never synthesize replacement scenes."""
from pathlib import Path

from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat


SIZE = (1080, 1920)


def _saliency_score(image):
    gray = image.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return ImageStat.Stat(edges).mean[0] + 0.22 * ImageStat.Stat(gray).stddev[0]


def _best_portrait_crop(image, prefer_right=False):
    """Find a high-detail 9:16 crop; return None when cropping discards too much context."""
    width, height = image.size
    target_width = max(1, round(height * 9 / 16))
    if width <= target_width:
        return None
    step = max(1, (width - target_width) // 24)
    candidates = []
    for left in range(0, width - target_width + 1, step):
        crop = image.crop((left, 0, left + target_width, height))
        score = _saliency_score(crop)
        position = left / max(1, width - target_width)
        if prefer_right:
            score += 0.08 * score * position
        candidates.append((score, left))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    scores = [item[0] for item in candidates]
    median = sorted(scores)[len(scores) // 2]
    best, left = candidates[0]
    if best <= 0 or (median and best < median * 1.12):
        return None
    return image.crop((left, 0, left + target_width, height))


def reframe(image, *, prefer_right=False, zoom=1.0):
    """Create a vertical frame with smart crop or a blurred full-frame letterbox."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageEnhance.Color(image).enhance(1.06)
    image = ImageEnhance.Contrast(image).enhance(1.04)
    if image.width / image.height <= 9 / 16:
        crop = image
    else:
        crop = _best_portrait_crop(image, prefer_right=prefer_right)
    if crop is not None:
        if zoom > 1:
            w, h = crop.size
            nw, nh = round(w / zoom), round(h / zoom)
            crop = crop.crop(((w-nw)//2, (h-nh)//2, (w+nw)//2, (h+nh)//2))
        foreground = ImageOps.fit(crop, SIZE, method=Image.Resampling.LANCZOS)
        canvas = foreground
    else:
        background = ImageOps.fit(image, SIZE, method=Image.Resampling.LANCZOS)
        background = background.filter(ImageFilter.GaussianBlur(25))
        background = ImageEnhance.Brightness(background).enhance(0.48)
        foreground = ImageOps.contain(image, (SIZE[0], 650), method=Image.Resampling.LANCZOS)
        y = 790 - foreground.height // 2
        canvas = background
        canvas.paste(foreground, ((SIZE[0]-foreground.width)//2, y))
    canvas = ImageEnhance.Sharpness(canvas).enhance(1.12)
    canvas = canvas.filter(ImageFilter.UnsharpMask(radius=1.4, percent=75, threshold=4))
    # Protect the banner and lower caption lanes with subtle, feathered dimming.
    shade = Image.new("RGBA", SIZE, (0, 0, 0, 0))
    pixels = shade.load()
    for y in range(SIZE[1]):
        top = max(0.0, 1 - abs(y - 300) / 260)
        bottom = max(0.0, 1 - abs(y - 1330) / 260)
        alpha = round(42 * max(top, bottom))
        if alpha:
            for x in range(SIZE[0]):
                pixels[x, y] = (0, 0, 0, alpha)
    return Image.alpha_composite(canvas.convert("RGBA"), shade).convert("RGB")


def source_images(output_dir):
    """Load the original thumbnail and highest-quality downloaded captures in stable order."""
    output_dir = Path(output_dir)
    candidates = []
    for path in [output_dir / "original_thumbnail.png",
                 *(output_dir / "captures" / f"capture_{i}.png" for i in (1, 2, 3))]:
        if path.is_file():
            try:
                with Image.open(path) as image:
                    candidates.append((path.name, image.convert("RGB").copy()))
            except (OSError, ValueError):
                continue
    return candidates


def create_scene_frames(output_dir, image_dir, count=4):
    """Write numbered scene frames from source imagery; no diffusion model is loaded."""
    output_dir, image_dir = Path(output_dir), Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    sources = source_images(output_dir)
    if not sources:
        raise FileNotFoundError("No original thumbnail or source captures are available")
    created = []
    for index in range(count):
        name, source = sources[index % len(sources)]
        # Reuse each original once; repeated sources receive a restrained closer crop.
        zoom = 1.0 if index < len(sources) else 1.08 + 0.04 * (index - len(sources))
        frame = reframe(source, prefer_right=(index == 0), zoom=zoom)
        path = image_dir / f"{index + 1:02d}.png"
        frame.save(path, optimize=True)
        created.append({"scene": index + 1, "source": name, "path": str(path),
                        "size": list(frame.size), "method": "source_reframe"})
    return created
