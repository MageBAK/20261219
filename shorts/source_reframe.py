"""Separate OCR text regions from visual objects, then compose source-derived 9:16 scenes."""
from io import BytesIO
from pathlib import Path
import json
import re

from PIL import Image, ImageFilter, ImageOps, ImageStat

from .progress import audit, artifact_read, artifact_write, log, quiet_output

SIZE = (1080, 1920)
_OCR = None
_DETECTOR = None
_SEGMENTER = None
_TORCH_THREADS_CONFIGURED = False
_UI_TERMS = ("sign in", "unable to sign", "login", "log in", "error",
             "connection failed", "try again", "epic games", "playstation network")


def _rapid_ocr(image):
    """Return independent OCR text objects in original-frame pixel coordinates."""
    global _OCR
    try:
        import numpy as np
        from importlib.metadata import version
        from rapidocr_onnxruntime import RapidOCR
        rapidocr_version = version("rapidocr-onnxruntime")
        if _OCR is None:
            log(f"ENGINE | loading | RapidOCR | version={rapidocr_version}")
            with quiet_output():
                _OCR = RapidOCR()
        sample = ImageOps.contain(image.convert("RGB"), (1280, 1280))
        sx, sy = image.width / sample.width, image.height / sample.height
        result, _ = _OCR(np.asarray(sample))
        objects = []
        for row in result or []:
            polygon, text, confidence = row[0], str(row[1]).strip(), float(row[2])
            if not text or confidence < 0.35:
                continue
            xs, ys = [p[0] for p in polygon], [p[1] for p in polygon]
            objects.append({"text": text[:160], "confidence": round(confidence, 3),
                "bbox": [round(min(xs)*sx), round(min(ys)*sy),
                         round(max(xs)*sx), round(max(ys)*sy)]})
        return objects
    except Exception:
        return _tesseract_ocr(image)


def _tesseract_ocr(image):
    """Fallback OCR when RapidOCR's ONNX runtime/model cannot initialize."""
    import subprocess
    from io import BytesIO
    try:
        sample = ImageOps.contain(image.convert("RGB"), (960, 960))
        data = BytesIO()
        sample.save(data, format="PNG")
        result = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
            input=data.getvalue(), capture_output=True, timeout=15, check=True)
        sx, sy = image.width/sample.width, image.height/sample.height
        objects = []
        for row in result.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
            fields = row.split("\t")
            if len(fields) < 12 or not fields[11].strip():
                continue
            try:
                confidence = float(fields[10])/100
                x, y, w, h = map(int, fields[6:10])
            except ValueError:
                continue
            if confidence >= .60 and w > 0 and h > 0 and len(re.findall(r"\w", fields[11])) >= 3:
                objects.append({"text": fields[11].strip()[:160], "confidence": round(confidence, 3),
                    "bbox": [round(x*sx), round(y*sy), round((x+w)*sx), round((y+h)*sy)]})
        return objects
    except Exception:
        return []


def _configure_torch_threads():
    """Bound PyTorch CPU inference to the four-core runner budget."""
    global _TORCH_THREADS_CONFIGURED
    import torch
    if not _TORCH_THREADS_CONFIGURED:
        torch.set_num_threads(4)
        try:
            # Keep inter-op parallelism conservative; intra-op uses the four-core budget.
            torch.set_num_interop_threads(1)
        except RuntimeError as exc:
            audit("torch_interop_thread_config", requested=1, applied=False,
                  reason=type(exc).__name__, error_message=str(exc).strip()[:300])
        _TORCH_THREADS_CONFIGURED = True
    return torch


def _visual_objects(image):
    """Detect COCO objects with YOLOv8n; each result is independent of OCR regions."""
    global _DETECTOR
    try:
        _configure_torch_threads()
        import logging
        with quiet_output():
            from ultralytics import YOLO, __version__ as ultralytics_version
            from ultralytics.utils import LOGGER as ultralytics_logger
            ultralytics_logger.setLevel(logging.ERROR)
        if _DETECTOR is None:
            log(f"ENGINE | loading | YOLOv8n | weights=yolov8n.pt | ultralytics={ultralytics_version}")
            with quiet_output():
                _DETECTOR = YOLO("yolov8n.pt")
        result = _DETECTOR.predict(image.convert("RGB"), imgsz=640, conf=.30, verbose=False)[0]
        objects = []
        for box in result.boxes:
            x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
            if x2 <= x1 or y2 <= y1:
                continue
            objects.append({"label": result.names[int(box.cls[0])],
                "confidence": round(float(box.conf[0]), 3),
                "bbox": [x1, y1, x2, y2]})
        objects.sort(key=lambda item: item["confidence"], reverse=True)
        return objects[:12]
    except Exception:
        return _yolos_fallback(image)


def _yolos_fallback(image):
    """Use the already-installed Transformers vision stack for person-only detection."""
    global _DETECTOR
    try:
        torch = _configure_torch_threads()
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        if not isinstance(_DETECTOR, tuple):
            model_id = "hustvl/yolos-tiny"
            log(f"ENGINE | loading | YOLOS-Tiny | repo={model_id}")
            with quiet_output():
                processor = AutoImageProcessor.from_pretrained(model_id)
                model = AutoModelForObjectDetection.from_pretrained(model_id).eval()
            _DETECTOR = (processor, model)
        processor, model = _DETECTOR
        inputs = processor(images=image.convert("RGB"), return_tensors="pt")
        with torch.inference_mode():
            outputs = model(**inputs)
        sizes = torch.tensor([image.size[::-1]])
        result = processor.post_process_object_detection(outputs, threshold=.55,
                                                           target_sizes=sizes)[0]
        rows = []
        for score, label, box in zip(result["scores"], result["labels"], result["boxes"]):
            name = str(model.config.id2label.get(int(label), "")).casefold()
            if name == "person":
                rows.append({"label": "person", "confidence": round(float(score), 3),
                             "bbox": [int(v) for v in box.tolist()]})
        return rows[:8]
    except Exception:
        return []


def _foreground_mask(image):
    """Return U2Netp salient-object alpha mask; None means preserve the complete source."""
    global _SEGMENTER
    try:
        from rembg import new_session, remove
        if _SEGMENTER is None:
            log("ENGINE | loading | U2Netp | rembg model=u2netp")
            with quiet_output():
                _SEGMENTER = new_session("u2netp")
        raw = remove(image.convert("RGB"), session=_SEGMENTER, only_mask=True)
        mask = (raw if isinstance(raw, Image.Image) else Image.open(BytesIO(raw))).convert("L")
        return mask.resize(image.size, Image.Resampling.BILINEAR)
    except Exception:
        return None


def analyze_frame(image):
    """Build two disjoint semantic layers: OCR text_objects and detector visual_objects."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    text_objects = _rapid_ocr(image)
    visual_objects = _visual_objects(image)
    mask = _foreground_mask(image)
    text_area = sum(max(0, o["bbox"][2]-o["bbox"][0]) *
                    max(0, o["bbox"][3]-o["bbox"][1]) for o in text_objects)
    text_ratio = min(1.0, text_area / max(1, image.width*image.height))
    text = " ".join(o["text"] for o in text_objects).casefold()
    ui_like = (text_ratio >= .20 or any(term in text for term in _UI_TERMS)
               or (len(text_objects) >= 5 and text_ratio >= .055 and not visual_objects))
    return {"size": list(image.size), "text_objects": text_objects,
            "visual_objects": visual_objects, "text_area_ratio": round(text_ratio, 4),
            "ui_like": ui_like, "foreground_mask": mask}


def _intersection(a, b):
    return max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))


def _crop_around_object(image, obj, text_objects, zoom=1.0, previous=()):
    """Choose a portrait crop, favoring subject coverage, clear edges and then centering."""
    w, h = image.size
    x1, y1, x2, y2 = obj["bbox"]
    cx, cy = (x1+x2)/2, (y1+y2)/2
    height = min(h, round(w*16/9))
    minimum = max(y2-y1, (x2-x1)*16/9)
    # Keep some background even when the detector has only found a face.
    zoom = max(1., min(1.36, float(zoom)))
    # Cap the contextual extent before zooming; otherwise tall subjects silently
    # produce the very same full-height window at every magnification.
    contextual = min(height, max(minimum*1.55, height*.80))
    height = min(height, max(1, round(max(minimum*1.06, contextual/zoom))))
    width = max(1, min(w, round(height*9/16)))
    choices = []
    for dx in (0, -.08, .08, -.18, .18, -.32, .32):
        for dy in (0, -.10, .10, -.22, .22, -.35, .35):
            left = max(0, min(w-width, round(cx-width/2+dx*width)))
            top = max(0, min(h-height, round(cy-height/2+dy*height)))
            box = (left, top, left+width, top+height)
            overlap = sum(_intersection(box, t["bbox"]) for t in text_objects)/(width*height)
            distance = abs(left + width/2 - cx)/width + abs(top + height/2 - cy)/height
            # Prefer a distinct view after preserving subject coverage and avoiding type.
            similarity = max((_intersection(box, prior) / max(
                width*height, (prior[2]-prior[0])*(prior[3]-prior[1]))
                for prior in previous), default=0.)
            penalty = similarity if similarity >= .90 else 0.
            choices.append(((-_intersection(box, obj["bbox"]), overlap, penalty, distance), box))
    score, box = min(choices)
    return box, round(score[1], 5)


def _metrics(image):
    small = image.convert("RGB").resize((96, 96))
    gray = small.convert("L")
    edges = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES)).mean[0]
    saturation = ImageStat.Stat(small.convert("HSV").getchannel("S")).mean[0]
    contrast = ImageStat.Stat(gray).stddev[0]
    return edges, saturation, contrast


def frame_quality(image, analysis=None):
    analysis = analysis or analyze_frame(image)
    edges, color, contrast = _metrics(image)
    objects = analysis.get("visual_objects") or []
    detector_confidence = max((float(item.get("confidence", 0) or 0) for item in objects), default=0.0)
    score = (edges*.42 + color*.24 + contrast*.34
             - analysis["text_area_ratio"]*180 + detector_confidence*45
             + min(len(objects), 4)*2)
    low_detail = edges < 3.2 and color < 22 and contrast < 24
    return {"score": round(score, 2), "detector_confidence": round(detector_confidence, 3),
            "text_area_ratio": analysis["text_area_ratio"],
            "text_count": len(analysis["text_objects"]),
            "visual_count": len(objects),
            "ui_like": analysis["ui_like"], "usable": not analysis["ui_like"] and not low_detail}


def _content_bounds(image):
    """Remove black bars while retaining coordinates of the full-size OCR/detector input."""
    w, h = image.size
    gray = image.convert("L")
    def black(y):
        stat = ImageStat.Stat(gray.crop((0, y, w, y+1)))
        return stat.mean[0] < 6 and stat.stddev[0] < 4
    margin = 0
    while margin < h//4 and black(margin) and black(h-1-margin):
        margin += 1
    if not 3 <= margin < h//4:
        margin = 0
    return (0, margin, w, h-margin)


def _letter_band(image):
    """Locate a row of bright, similarly sized glyphs missed by OCR, without transcribing it."""
    try:
        import numpy as np
        from scipy.ndimage import find_objects, label
    except ImportError:
        return None
    sample = ImageOps.contain(image, (480, 360))
    w, h = sample.size
    bright = np.asarray(sample).min(axis=2) > 150
    components = find_objects(label(bright)[0])
    boxes = [(x.start, y.start, x.stop, y.stop) for y, x in components
             if .05*h <= y.stop-y.start <= .18*h and .2 <= (x.stop-x.start)/(y.stop-y.start) <= 1.35
             and (y.start > h*.58 or y.stop < h*.30)]
    for x, y, right, bottom in boxes:
        height = bottom-y
        row = [b for b in boxes if abs(b[1]-y) < height*.55
               and .68*height <= b[3]-b[1] <= 1.45*height]
        if len(row) < 6:
            continue
        left, upper = min(b[0] for b in row), min(b[1] for b in row)
        right, lower = max(b[2] for b in row), max(b[3] for b in row)
        if right-left >= w*.23 and sum(b[2]-b[0] for b in row) > (right-left)*.48:
            return [round((left-3)*image.width/w), round((upper-4)*image.height/h),
                    round((right+3)*image.width/w), round((lower+4)*image.height/h)]
    return None


def reframe(image, *, prefer_right=False, zoom=1.0, subject_box=None, text_objects=None,
            foreground_mask=None, return_layout=False, size=SIZE, previous=(),
            horizontal_flip=False):
    """Crop untouched source pixels. A segmentation mask can locate but never replace pixels."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    bounds = _content_bounds(image)
    top = bounds[1]
    content = image.crop(bounds)
    width, height = content.size
    def local(box):
        return [box[0], box[1]-top, box[2], box[3]-top]
    text = [{"bbox": local(item["bbox"])} for item in text_objects or []]
    band = _letter_band(content)
    if band:
        text.append({"bbox": band})
    box = local(subject_box) if subject_box else None
    if not box and foreground_mask is not None:
        mask = foreground_mask.crop(bounds).point(lambda p: 255 if p > 128 else 0)
        box = mask.getbbox()
    has_subject_box = box is not None
    if not box:
        # A low-confidence detector result is not a crop anchor. Use the central
        # 20–80% source region and let the portrait crop retain its center.
        box = [width*.20, height*.20, width*.80, height*.80]
        if width <= height*9/16+1:
            box = [0, 0, width, height]
    prior = [local(region) for region in previous]
    crop, overlap = _crop_around_object(content, {"bbox": box}, text, zoom=zoom, previous=prior)
    if overlap and text:
        # If shifting was insufficient, tighten only as far as object coverage allows.
        for scale in (1.16, 1.30, 1.36):
            if scale <= zoom:
                continue
            smaller, score = _crop_around_object(content, {"bbox": box}, text, zoom=scale, previous=prior)
            if score < overlap:
                crop, overlap = smaller, score
            if not overlap:
                break

    if has_subject_box:
        # Leave 28% headroom where possible without cutting off the subject below.
        # When the source itself has insufficient headroom, extend its top edge with
        # a blurred, color-matched strip rather than clipping or generating the subject.
        crop_height = crop[3] - crop[1]
        required_top = max(round(box[1] - crop_height*.28), round(box[3]) - crop_height)
        headroom_padding = max(0, -required_top)
        adjusted_top = max(0, required_top)
        headroom_ratio = round((box[1] - required_top) / max(1, crop_height), 4)
        if crop[1] > required_top:
            if headroom_padding:
                edge = content.crop((0, 0, width, 1)).resize(
                    (width, headroom_padding), Image.Resampling.BICUBIC)
                edge = edge.filter(ImageFilter.GaussianBlur(
                    radius=min(36, max(8, headroom_padding/3))))
                expanded = Image.new("RGB", (width, height + headroom_padding))
                expanded.paste(edge, (0, 0))
                expanded.paste(content, (0, headroom_padding))
                # The original image starts below the padding in the expanded canvas.
                crop_image = expanded.crop((crop[0], 0, crop[2], crop_height))
            else:
                crop_image = content.crop((crop[0], adjusted_top,
                                           crop[2], adjusted_top + crop_height))
            crop = [crop[0], required_top, crop[2], required_top + crop_height]
        else:
            crop_image = content.crop(crop)
            headroom_ratio = round((box[1] - crop[1]) / max(1, crop_height), 4)
            headroom_padding = 0
    else:
        # A center crop is not a detected subject; do not push the whole frame down.
        crop_image = content.crop(crop)
        headroom_ratio = None
        headroom_padding = 0
    # Headroom can change which OCR regions are visible after the initial search.
    area = (crop[2] - crop[0]) * (crop[3] - crop[1])
    overlap = sum(_intersection(crop, item["bbox"]) for item in text) / max(1, area)
    crop = [crop[0], crop[1]+top, crop[2], crop[3]+top]
    frame = ImageOps.fit(crop_image, size, method=Image.Resampling.LANCZOS)
    if horizontal_flip:
        frame = ImageOps.mirror(frame)
    layout = {"mode": "clean_crop", "crop_box": crop, "ocr_overlap": overlap,
              "source_size": list(image.size), "guide_size": list(size),
              "zoom": round(float(zoom), 2), "horizontal_flip": bool(horizontal_flip),
              "headroom_ratio": headroom_ratio, "headroom_padding_top": headroom_padding}
    return (frame, layout) if return_layout else frame


def blur_letterbox(image, *, size=SIZE, text_objects=(), return_layout=False):
    """Preserve the complete source frame over a blurred, color-matched portrait backdrop."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    background = ImageOps.fit(image, size, method=Image.Resampling.LANCZOS)
    background = background.filter(ImageFilter.GaussianBlur(radius=max(18, round(size[0]*.035))))
    background = Image.blend(background, Image.new("RGB", size, "#101018"), .16)
    foreground = ImageOps.contain(image, size, method=Image.Resampling.LANCZOS)
    x, y = (size[0]-foreground.width)//2, (size[1]-foreground.height)//2
    # A soft edge keeps the entire original frame visible without a hard inset border.
    mask = Image.new("L", foreground.size, 255)
    edge = max(8, round(min(foreground.size)*.025))
    mask = mask.filter(ImageFilter.GaussianBlur(edge))
    background.paste(foreground, (x, y), mask)
    crop = [0, 0, image.width, image.height]
    overlap = sum(_intersection(crop, item["bbox"]) for item in text_objects) / (image.width * image.height)
    layout = {"mode": "blur_letterbox", "crop_box": crop, "ocr_overlap": overlap,
              "source_size": list(image.size), "guide_size": list(size),
              "visual_object": None, "horizontal_flip": False}
    return (background, layout) if return_layout else background


def source_images(output_dir):
    """Analyze all source frames, persist coordinate maps, and reject obvious UI/error screens."""
    output_dir = Path(output_dir)
    paths = [output_dir/"original_thumbnail.png",
             *(output_dir/f"capture_{i}.png" for i in range(1, 13))]
    candidates, rejected, object_map = [], [], {}
    cache_path = None
    mask_dir = output_dir
    try:
        cached = artifact_read("source_objects.json", {})
        cached_frames = cached.get("frames", {}) if cached.get("schema") == "clean_crop.v2" else {}
    except (OSError, ValueError):
        cached_frames = {}
    for path in paths:
        if not path.is_file():
            continue
        try:
            stat = path.stat()
            with Image.open(path) as source:
                frame = source.convert("RGB").copy()
            cached = cached_frames.get(path.name, {})
            if cached.get("file_size") == stat.st_size and cached.get("mtime_ns") == stat.st_mtime_ns:
                analysis = {k:v for k,v in cached.items()
                            if k in ("size","text_objects","visual_objects","text_area_ratio","ui_like")}
                mask_path = mask_dir/("mask_"+path.stem+".png")
                analysis["foreground_mask"] = None
                if cached.get("has_mask") and mask_path.is_file():
                    with Image.open(mask_path) as saved:
                        analysis["foreground_mask"] = saved.convert("L")
            else:
                analysis = analyze_frame(frame)
            quality = frame_quality(frame, analysis)
            record = {k:v for k,v in analysis.items() if k != "foreground_mask"}
            record.update(file_size=stat.st_size, mtime_ns=stat.st_mtime_ns, quality=quality)
            object_map[path.name] = record
            mask = analysis.get("foreground_mask")
            record["has_mask"] = mask is not None
            if mask is not None:
                
                mask.save(mask_dir/("mask_"+path.stem+".png"))
            # The original thumbnail is reference-only: OCR/UI text may disqualify
            # it as a clean crop, but must not prevent VLM from observing its characters.
            # Explicit login/error screens remain excluded from visual analysis.
            poster_text = " ".join(item.get("text", "").casefold()
                                   for item in analysis.get("text_objects", []))
            poster_block_terms = ("sign in", "unable to sign", "login", "log in",
                                  "connection failed", "try again")
            poster_reference = (path.name == "original_thumbnail.png"
                                and not any(term in poster_text for term in poster_block_terms))
            if quality["usable"] or poster_reference:
                if poster_reference and not quality["usable"]:
                    analysis["reference_only"] = True
                    record["reference_only"] = True
                candidates.append((path.name, frame, analysis, quality["score"]))
            else:
                rejected.append({"name":path.name, **quality})
        except (OSError, ValueError):
            continue
    artifact_write("source_objects.json", {"schema":"clean_crop.v2","frames":object_map,"rejected_frames":rejected}, stage_name="03_visual")
    candidates.sort(key=lambda item:item[3],reverse=True)
    source_images.last_rejected = rejected
    source_images.last_quality = [{"name":n,"score":s} for n,_,_,s in candidates]
    return [(name,image,analysis) for name,image,analysis,_ in candidates]


source_images.last_rejected = []
source_images.last_quality = []


def _scene_object(objects, subject):
    """Prefer a detector box matching the visually observed noun phrase."""
    text = str(subject or "").casefold()
    aliases = {
        "person": ("person", "man", "woman", "human", "character", "figure"),
        "car": ("car", "vehicle", "automobile"),
        "truck": ("truck", "lorry"),
        "bus": ("bus",),
        "airplane": ("airplane", "plane", "aircraft"),
        "bird": ("bird",),
        "cat": ("cat", "feline"),
        "dog": ("dog", "wolf", "canine"),
        "horse": ("horse",),
        "elephant": ("elephant",),
        "bear": ("bear",),
        "boat": ("boat", "ship", "vessel"),
        "motorcycle": ("motorcycle", "motorbike"),
        "bicycle": ("bicycle", "bike"),
    }
    ranked = []
    for item in objects or []:
        confidence = float(item.get("confidence", 0) or 0)
        if confidence < .5:
            continue
        label = str(item.get("label") or "").casefold()
        x1, y1, x2, y2 = item.get("bbox") or (0, 0, 0, 0)
        area = max(0, x2-x1) * max(0, y2-y1)
        matched = label in text
        for canonical, words in aliases.items():
            if label == canonical and any(word in text for word in words):
                matched = True
        if text and not matched and re.search(r"\b(?:monster|dragon|reptilian|kaiju)\b", text):
            continue
        score = (1000 if matched else 0) + confidence * 100 + area / 10000
        ranked.append((score, item))
    return max(ranked, key=lambda row: row[0])[1] if ranked else None


def _other_silhouette(mask, previous):
    """Find a separate prominent silhouette outside all previously used portrait crops."""
    if mask is None or not previous:
        return None
    remaining = mask.point(lambda p: 255 if p > 12 else 0)
    for left, _, right, _ in previous:
        remaining.paste(0, (left, 0, right, mask.height))
    box = remaining.getbbox()
    if not box or box[3]-box[1] < mask.height*.35 or box[2]-box[0] < mask.width*.07:
        return None
    # A shape clipped by the preceding crop is part of the same subject, not another view.
    if any(min(abs(box[2]-left), abs(box[0]-right)) < mask.width*.035
           for left, _, right, _ in previous):
        return None
    if remaining.histogram()[255] < mask.width*mask.height*.025:
        return None
    return list(box)


def create_scene_frames(output_dir, image_dir, count=4, scene_specs=None, *, size=SIZE):
    """Bind each scene to its selected VLM frame and best observed subject box."""
    output_dir,image_dir=Path(output_dir),Path(image_dir)

    image_dir.mkdir(parents=True, exist_ok=True)
    sources=source_images(output_dir)
    if not sources:
        raise FileNotFoundError("No visually usable source frames; UI/error screens were rejected")
    by_name = {name: (source, analysis) for name, source, analysis in sources
               if name != "original_thumbnail.png"}
    specs = list(scene_specs or [])
    created=[]
    regions = {}
    # Only the standalone preview has no editorial plan. Production always pins visual_ref.
    if scene_specs is None:
        sources.sort(key=lambda row: row[0] != "original_thumbnail.png")
        specs = [{"visual_ref": Path(sources[i % len(sources)][0]).stem} for i in range(count)]
    for index in range(count):
        spec = specs[index] if index < len(specs) else {}
        ref = str(spec.get("visual_ref") or "")
        requested = ref + ".png" if ref and not ref.endswith(".png") else ref
        if requested in ("original", "original.png", "original_thumbnail"):
            requested = "original_thumbnail.png"
        selected = by_name.get(requested)
        selection_fallback = ""
        if selected is None:
            reason = "requested_visual_ref_unavailable" if ref else "no_visual_ref"
            audit("scene_source_selection_rejected", scene=index+1,
                  requested_visual_ref=ref, reason=reason)
            raise FileNotFoundError(
                f"Scene {index+1} has no matching usable source frame for visual_ref={ref!r}"
            )
        name = requested
        source, analysis = selected
        visual = spec.get("visual") or {}
        subject = str(spec.get("source_subject") or visual.get("subject") or "")
        objects = analysis.get("visual_objects") or []
        prior = regions.setdefault(name, [])
        seen = len(prior)
        obj = (objects[seen % len(objects)] if scene_specs is None and objects
               else _scene_object(objects, subject))
        box = obj.get("bbox") if obj else None
        low_confidence_only = bool(objects) and not any(
            float(item.get("confidence", 0) or 0) >= .5 for item in objects)
        mask = None if low_confidence_only else analysis.get("foreground_mask")
        # Do not swap a specifically described subject for a different silhouette.
        generic = subject.strip().lower() in {"", "person", "figure", "character"}
        alternate = _other_silhouette(mask, prior) if scene_specs is not None and generic else None
        if alternate:
            box, obj = alternate, None
        framing = str(spec.get("framing") or "").casefold()
        # For repeated captures, alternate a true wide crop and a 36% tighter
        # crop. Mirror alternate views to avoid near-identical compositions.
        if alternate:
            zoom = 1.0
            flip = False
        elif seen:
            zoom = 1.36 if ("close" in framing or seen % 2 == 1) else 1.0
            flip = seen % 2 == 1
        else:
            zoom = 1.0
            flip = False
        # A portrait window cannot contain a subject wider than its maximum width.
        # Preserve the complete frame in that case and when detection missed.
        if not box or box[2] - box[0] > round(source.height * 9 / 16):
            frame, layout = blur_letterbox(source, size=size, return_layout=True,
                                           text_objects=analysis.get("text_objects", []))
        else:
            frame, layout = reframe(source, prefer_right=index%2 == 1, previous=prior,
                                    zoom=zoom, horizontal_flip=flip, size=size,
                                    text_objects=analysis.get("text_objects", []), subject_box=box,
                                    foreground_mask=mask, return_layout=True)
        layout["alternate_silhouette"] = alternate
        layout["visual_object"] = obj
        layout["repeat_crop"] = layout["crop_box"] in prior
        prior.append(layout["crop_box"])
        path=image_dir/f"{index+1:02d}.png"
        frame.save(path,optimize=True)
        audit("scene_source_selection", scene=index+1, requested_visual_ref=ref,
              selected_source=name, source_subject=subject, detector_object=obj,
              fallback_reason=selection_fallback, candidate_count=len(analysis.get("visual_objects") or []),
              text_regions=len(analysis.get("text_objects") or []))
        created.append({"scene":index+1,"source":name,"path":str(path),
            "size":list(frame.size),"visual_ref":ref,"source_subject":subject,
            "visual_object":obj,"selection_fallback":selection_fallback,
            "text_objects_avoided":layout["ocr_overlap"] == 0,"layout":layout})
    return created
