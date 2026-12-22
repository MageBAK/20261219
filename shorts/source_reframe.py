"""Reuse valid source-video frames and detected subjects as 9:16 assets; never synthesize scenes."""
from pathlib import Path
import json
import subprocess

from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat

SIZE = (1080, 1920)
_DETECTOR = None


def _metrics(image):
    small = image.convert("RGB").resize((96, 96))
    gray = small.convert("L")
    edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    colorfulness = ImageStat.Stat(small.convert("HSV").getchannel("S")).mean[0]
    contrast = sum(ImageStat.Stat(gray).stddev)
    return edges, colorfulness, contrast


def _ocr_text_ratio(image):
    """Estimate the fraction of a frame occupied by readable UI/text using installed Tesseract."""
    try:
        import io
        sample = ImageOps.contain(image.convert("RGB"), (640, 640))
        data = io.BytesIO()
        sample.save(data, format="PNG")
        result = subprocess.run(
            ["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
            input=data.getvalue(), capture_output=True, timeout=12, check=True)
        rows = result.stdout.decode("utf-8", errors="replace").splitlines()[1:]
        boxes = []
        for row in rows:
            fields = row.split("\t")
            if len(fields) < 12:
                continue
            try:
                confidence = float(fields[10])
                left, top, width, height = map(int, fields[6:10])
            except (ValueError, IndexError):
                continue
            if confidence >= 30 and len(fields) >= 12 and fields[11].strip():
                recognized.append(fields[11].strip().casefold())
            if confidence >= 45 and width > 0 and height > 0:
                boxes.append((left, top, left + width, top + height))
        if not boxes:
            return 0.0, 0, " ".join(recognized)
        area = sum((r-l)*(b-t) for l,t,r,b in boxes)
        return min(1.0, area / max(1, sample.width * sample.height)), len(boxes), " ".join(recognized)
    except (OSError, subprocess.SubprocessError, ValueError):
        return 0.0, 0, ""


def frame_quality(image):
    """Reject text-heavy, low-visual-content UI frames; retain colorful gameplay."""
    edges, colorfulness, contrast = _metrics(image)
    text_ratio, text_count, recognized = _ocr_text_ratio(image)
    score = edges * 0.42 + colorfulness * 0.24 + contrast * 0.34 - text_ratio * 180
    ui_terms = ("sign in", "unable to sign", "login", "log in", "error",
                "connection failed", "try again", "epic games")
    ui_like = ((text_count >= 5 and text_ratio >= 0.055 and colorfulness < 75)
               or any(term in recognized for term in ui_terms))
    low_detail = edges < 3.2 and colorfulness < 22 and contrast < 24
    return {"score": round(score, 2), "text_ratio": round(text_ratio, 4),
            "text_count": text_count, "edges": round(edges, 2),
            "colorfulness": round(colorfulness, 2), "ui_like": ui_like,
            "usable": not ui_like and not low_detail}


def _saliency_score(image):
    gray = image.convert("L")
    edges = gray.filter(ImageFilter.FIND_EDGES)
    return ImageStat.Stat(edges).mean[0] + 0.22 * ImageStat.Stat(gray).stddev[0]


def _detected_subject_boxes(image):
    """Return person boxes from a small COCO detector; gracefully fall back when unavailable."""
    global _DETECTOR
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        if _DETECTOR is None:
            model_id = "hustvl/yolos-tiny"
            processor = AutoImageProcessor.from_pretrained(model_id)
            model = AutoModelForObjectDetection.from_pretrained(model_id).eval()
            _DETECTOR = (processor, model)
        processor, model = _DETECTOR
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        target_sizes = torch.tensor([image.size[::-1]])
        results = processor.post_process_object_detection(
            outputs, threshold=0.55, target_sizes=target_sizes)[0]
        boxes = []
        for score, label, box in zip(results["scores"], results["labels"], results["boxes"]):
            label_name = str(model.config.id2label.get(int(label), "")).casefold()
            if label_name != "person":
                continue
            left, top, right, bottom = [int(v) for v in box.tolist()]
            w, h = right-left, bottom-top
            if w < image.width * 0.035 or h < image.height * 0.08:
                continue
            pad_x, pad_y = int(w * 0.28), int(h * 0.18)
            bounds = (max(0, left-pad_x), max(0, top-pad_y),
                      min(image.width, right+pad_x), min(image.height, bottom+pad_y))
            boxes.append((float(score), bounds))
        return [box for _, box in sorted(boxes, reverse=True)[:4]]
    except Exception:
        return []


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


def reframe(image, *, prefer_right=False, zoom=1.0, subject_box=None):
    """Create a vertical frame around a detected subject or preserve the full source frame."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageEnhance.Color(image).enhance(1.06)
    image = ImageEnhance.Contrast(image).enhance(1.04)
    if subject_box:
        left, top, right, bottom = subject_box
        cx, cy = (left + right) / 2, (top + bottom) / 2
        box_w, box_h = right-left, bottom-top
        target_ratio = 9 / 16
        if box_w / max(1, box_h) < target_ratio:
            box_w = box_h * target_ratio
        else:
            box_h = box_w / target_ratio
        box_w, box_h = min(image.width, box_w * 1.35), min(image.height, box_h * 1.25)
        left = max(0, min(image.width - int(box_w), round(cx - box_w/2)))
        top = max(0, min(image.height - int(box_h), round(cy - box_h/2)))
        crop = image.crop((left, top, left + int(box_w), top + int(box_h)))
        foreground = ImageOps.fit(crop, SIZE, method=Image.Resampling.LANCZOS)
        canvas = foreground
    else:
        if image.width / image.height <= 9 / 16:
            crop = image
        else:
            crop = _best_portrait_crop(image, prefer_right=prefer_right)
        if crop is not None:
            if zoom > 1:
                w, h = crop.size
                nw, nh = round(w / zoom), round(h / zoom)
                crop = crop.crop(((w-nw)//2, (h-nh)//2, (w+nw)//2, (h+nh)//2))
            canvas = ImageOps.fit(crop, SIZE, method=Image.Resampling.LANCZOS)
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
    """Load only visually useful source frames; remove login/error screens when OCR detects them."""
    output_dir = Path(output_dir)
    candidates, rejected = [], []
    paths = [output_dir / "original_thumbnail.png",
             *(output_dir / "captures" / f"capture_{i}.png" for i in range(1, 13))]
    for path in paths:
        if not path.is_file():
            continue
        try:
            with Image.open(path) as image:
                frame = image.convert("RGB").copy()
            quality = frame_quality(frame)
            record = {"name": path.name, **quality}
            if quality["usable"]:
                candidates.append((path.name, frame, quality["score"]))
            else:
                rejected.append(record)
        except (OSError, ValueError):
            continue
    candidates.sort(key=lambda item: item[2], reverse=True)
    source_images.last_rejected = rejected
    source_images.last_quality = [{"name": n, "score": s} for n, _, s in candidates]
    return [(name, image) for name, image, _ in candidates]


source_images.last_rejected = []
source_images.last_quality = []


def create_scene_frames(output_dir, image_dir, count=4):
    """Create scenes from the best source frames and detected people; no diffusion inference."""
    output_dir, image_dir = Path(output_dir), Path(image_dir)
    image_dir.mkdir(parents=True, exist_ok=True)
    sources = source_images(output_dir)
    if not sources:
        raise FileNotFoundError("No visually usable source frames; UI/error screens were rejected")
    pool = []
    for name, source in sources:
        boxes = _detected_subject_boxes(source)
        if boxes:
            for box_index, box in enumerate(boxes):
                pool.append((name, source, box, "detected_person_crop"))
        else:
            pool.append((name, source, None, "source_reframe"))
    created = []
    for index in range(count):
        name, source, box, method = pool[index % len(pool)]
        zoom = 1.0 if index < len(pool) else 1.06 + 0.03 * (index - len(pool))
        frame = reframe(source, prefer_right=(index % 2 == 1), zoom=zoom, subject_box=box)
        path = image_dir / f"{index + 1:02d}.png"
        frame.save(path, optimize=True)
        created.append({"scene": index + 1, "source": name, "path": str(path),
                        "size": list(frame.size), "method": method,
                        "subject_box": list(box) if box else None})
    return created
