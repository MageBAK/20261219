"""Separate OCR text regions from visual objects, then compose source-derived 9:16 scenes."""
from io import BytesIO
from pathlib import Path
import json
import re

from PIL import Image, ImageEnhance, ImageFilter, ImageOps, ImageStat

SIZE = (1080, 1920)
_OCR = None
_DETECTOR = None
_SEGMENTER = None
_UI_TERMS = ("sign in", "unable to sign", "login", "log in", "error",
             "connection failed", "try again", "epic games", "playstation network")


def _iou(a, b):
    left, top = max(a[0], b[0]), max(a[1], b[1])
    right, bottom = min(a[2], b[2]), min(a[3], b[3])
    intersection = max(0, right-left) * max(0, bottom-top)
    area_a = max(1, a[2]-a[0]) * max(1, a[3]-a[1])
    area_b = max(1, b[2]-b[0]) * max(1, b[3]-b[1])
    return intersection / max(1, area_a + area_b - intersection)


def _rapid_ocr(image):
    """Return independent OCR text objects in original-frame pixel coordinates."""
    global _OCR
    try:
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR
        if _OCR is None:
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
            if confidence >= .35 and w > 0 and h > 0:
                objects.append({"text": fields[11].strip()[:160], "confidence": round(confidence, 3),
                    "bbox": [round(x*sx), round(y*sy), round((x+w)*sx), round((y+h)*sy)]})
        return objects
    except Exception:
        return []


def _visual_objects(image):
    """Detect COCO objects with YOLOv8n; each result is independent of OCR regions."""
    global _DETECTOR
    try:
        from ultralytics import YOLO
        if _DETECTOR is None:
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
        import torch
        from transformers import AutoImageProcessor, AutoModelForObjectDetection
        if not isinstance(_DETECTOR, tuple):
            model_id = "hustvl/yolos-tiny"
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
            _SEGMENTER = new_session("u2netp")
        raw = remove(image.convert("RGB"), session=_SEGMENTER, only_mask=True)
        mask = Image.open(BytesIO(raw)).convert("L")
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


def _crop_around_object(image, obj, text_objects, zoom=1.0):
    """Choose a varied 9:16 crop around an object with minimal OCR overlap."""
    x1, y1, x2, y2 = obj["bbox"]
    width, height = image.size
    ratio = 9/16
    min_h = max(y2-y1, int((x2-x1) / ratio))
    # Leave contextual space around the detected object; zoom variants can then differ.
    contextual_h = max(int((y2-y1)*1.5), int((x2-x1)*16/9))
    target_h = min(height, max(min_h, contextual_h))
    target_w = min(width, int(target_h * ratio))
    zoom = max(1.0, min(1.36, float(zoom or 1.0)))
    if zoom > 1.0:
        target_h = max(min_h, round(target_h / zoom))
        target_w = round(target_h * ratio)
    if target_w < x2-x1:
        target_w = x2-x1
        target_h = round(target_w / ratio)
    if target_h > height or target_w > width:
        target_h = min(height, max(y2-y1, int(width / ratio)))
        target_w = min(width, int(target_h * ratio))
    cx, cy = (x1+x2)/2, (y1+y2)/2
    candidates = []
    for dx in (-.18, -.09, 0, .09, .18):
        for dy in (-.10, 0, .10):
            left = max(0, min(width-target_w, round(cx-target_w/2+dx*target_w)))
            top = max(0, min(height-target_h, round(cy-target_h/2+dy*target_h)))
            box = (left, top, left+target_w, top+target_h)
            overlaps = sum(_iou(box, item["bbox"]) for item in text_objects)
            # Keep target object fully visible; prefer crops with less OCR overlap.
            contained = box[0] <= x1 and box[1] <= y1 and box[2] >= x2 and box[3] >= y2
            candidates.append((overlaps + (0 if contained else 5), box))
    candidates.sort(key=lambda row: row[0])
    return candidates[0][1], round(candidates[0][0], 4)


def _clean_text_regions(crop, crop_box, text_objects):
    """Inpaint only small OCR regions; otherwise caller should select another crop."""
    relevant = [o for o in text_objects if _iou(crop_box, o["bbox"]) > .01]
    if not relevant:
        return crop, 0
    try:
        import cv2
        import numpy as np
        frame = np.asarray(crop.convert("RGB")).copy()
        mask = np.zeros(frame.shape[:2], dtype=np.uint8)
        for item in relevant:
            x1, y1, x2, y2 = item["bbox"]
            x1, x2 = max(x1, crop_box[0])-crop_box[0], min(x2, crop_box[2])-crop_box[0]
            y1, y2 = max(y1, crop_box[1])-crop_box[1], min(y2, crop_box[3])-crop_box[1]
            if x2 > x1 and y2 > y1:
                cv2.rectangle(mask, (x1, y1), (x2, y2), 255, -1)
        cleaned = cv2.inpaint(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR), mask, 5, cv2.INPAINT_TELEA)
        return Image.fromarray(cv2.cvtColor(cleaned, cv2.COLOR_BGR2RGB)), len(relevant)
    except Exception:
        return crop, len(relevant)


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
    score = edges*.42 + color*.24 + contrast*.34 - analysis["text_area_ratio"]*180
    low_detail = edges < 3.2 and color < 22 and contrast < 24
    return {"score": round(score, 2), "text_area_ratio": analysis["text_area_ratio"],
            "text_count": len(analysis["text_objects"]),
            "visual_count": len(analysis["visual_objects"]),
            "ui_like": analysis["ui_like"], "usable": not analysis["ui_like"] and not low_detail}


def reframe(image, *, prefer_right=False, zoom=1.0, subject_box=None, text_objects=None, foreground_mask=None, return_layout=False):
    """Render source pixels as 9:16; never hallucinate or redraw an object."""
    image = ImageOps.exif_transpose(image).convert("RGB")
    image = ImageEnhance.Color(image).enhance(1.04)
    image = ImageEnhance.Contrast(image).enhance(1.03)
    if subject_box:
        crop_box, overlap = _crop_around_object(image, {"bbox": subject_box}, text_objects or [], zoom=zoom)
        crop = image.crop(crop_box)
        crop, cleaned = _clean_text_regions(crop, crop_box, text_objects or [])
        audit = {"crop_box": list(crop_box), "ocr_overlap": overlap, "text_regions_inpainted": cleaned}
        if foreground_mask is not None:
            mask = foreground_mask.crop(crop_box).filter(ImageFilter.GaussianBlur(1.5))
            subject = crop.convert("RGBA")
            subject.putalpha(mask)
            bg = ImageOps.fit(image, SIZE, method=Image.Resampling.LANCZOS)
            bg = ImageEnhance.Brightness(bg.filter(ImageFilter.GaussianBlur(28))).enhance(.52)
            subject.thumbnail((920, 1500), Image.Resampling.LANCZOS)
            x, y = (SIZE[0]-subject.width)//2, (SIZE[1]-subject.height)//2 + 60
            bg = bg.convert("RGBA")
            bg.alpha_composite(subject, (x, y))
            canvas = bg.convert("RGB")
            audit["background_segmentation"] = "u2netp"
        else:
            canvas = ImageOps.fit(crop, SIZE, method=Image.Resampling.LANCZOS)
            audit["background_segmentation"] = "unavailable_fallback_crop"
    else:
        width, height = image.size
        target_w = round(height*9/16)
        if width > target_w:
            starts = [round((width-target_w)*p) for p in (.0,.15,.3,.45,.6,.75,1.0)]
            candidates = []
            for left in starts:
                box = (left, 0, left+target_w, height)
                overlap = sum(_iou(box, item["bbox"]) for item in (text_objects or []))
                detail = ImageStat.Stat(image.crop(box).convert("L").filter(ImageFilter.FIND_EDGES)).mean[0]
                preferred = 1.0 if prefer_right else 0.0
                position = left / max(1, width-target_w)
                candidates.append((overlap*100-detail+abs(position-preferred)*20, box))
            _, box = min(candidates, key=lambda row: row[0])
            crop = image.crop(box)
            crop, cleaned = _clean_text_regions(crop, box, text_objects or [])
            canvas = ImageOps.fit(crop, SIZE, method=Image.Resampling.LANCZOS)
            audit = {"crop_box": list(box), "text_regions_inpainted": cleaned}
        else:
            bg = ImageOps.fit(image, SIZE, method=Image.Resampling.LANCZOS)
            bg = ImageEnhance.Brightness(bg.filter(ImageFilter.GaussianBlur(25))).enhance(.48)
            fg = ImageOps.contain(image, (SIZE[0], 650), method=Image.Resampling.LANCZOS)
            canvas = bg
            canvas.paste(fg, ((SIZE[0]-fg.width)//2, 790-fg.height//2))
            audit = {"mode": "source_plus_blurred_background"}
    canvas = ImageEnhance.Sharpness(canvas).enhance(1.1)
    canvas = canvas.filter(ImageFilter.UnsharpMask(radius=1.3, percent=65, threshold=4))
    return (canvas, audit) if return_layout else canvas


def source_images(output_dir):
    """Analyze all source frames, persist coordinate maps, and reject obvious UI/error screens."""
    output_dir = Path(output_dir)
    paths = [output_dir/"original_thumbnail.png",
             *(output_dir/"captures"/f"capture_{i}.png" for i in range(1, 13))]
    candidates, rejected, object_map = [], [], {}
    cache_path = output_dir/"source_objects.json"
    mask_dir = output_dir/"source_masks"
    try:
        cached = json.loads(cache_path.read_text(encoding="utf-8"))
        cached_frames = cached.get("frames", {})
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
                mask_path = mask_dir/(path.stem+".png")
                analysis["foreground_mask"] = Image.open(mask_path).convert("L").copy() if mask_path.is_file() else None
            else:
                analysis = analyze_frame(frame)
            quality = frame_quality(frame, analysis)
            record = {k:v for k,v in analysis.items() if k != "foreground_mask"}
            record.update(file_size=stat.st_size, mtime_ns=stat.st_mtime_ns, quality=quality)
            object_map[path.name] = record
            mask = analysis.get("foreground_mask")
            if mask is not None:
                mask_dir.mkdir(exist_ok=True)
                mask.save(mask_dir/(path.stem+".png"))
            if quality["usable"]:
                candidates.append((path.name, frame, analysis, quality["score"]))
            else:
                rejected.append({"name":path.name, **quality})
        except (OSError, ValueError):
            continue
    cache_path.write_text(json.dumps(
        {"schema":"text_objects+visual_objects.v1","frames":object_map,
         "rejected_frames":rejected},ensure_ascii=False,indent=2),encoding="utf-8")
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
        "bear": ("bear", "monster", "creature", "kaiju"),
        "boat": ("boat", "ship", "vessel"),
        "motorcycle": ("motorcycle", "motorbike"),
        "bicycle": ("bicycle", "bike"),
    }
    ranked = []
    for item in objects or []:
        label = str(item.get("label") or "").casefold()
        x1, y1, x2, y2 = item.get("bbox") or (0, 0, 0, 0)
        area = max(0, x2-x1) * max(0, y2-y1)
        matched = label in text
        for canonical, words in aliases.items():
            if label == canonical and any(word in text for word in words):
                matched = True
        score = (1000 if matched else 0) + float(item.get("confidence", 0)) * 100 + area / 10000
        ranked.append((score, item))
    return max(ranked, key=lambda row: row[0])[1] if ranked else None


def create_scene_frames(output_dir, image_dir, count=4, scene_specs=None):
    """Bind each scene to its selected VLM frame and best observed subject box."""
    output_dir,image_dir=Path(output_dir),Path(image_dir)
    image_dir.mkdir(parents=True,exist_ok=True)
    sources=source_images(output_dir)
    if not sources:
        raise FileNotFoundError("No visually usable source frames; UI/error screens were rejected")
    by_name = {name: (source, analysis) for name, source, analysis in sources}
    specs = list(scene_specs or [])
    created=[]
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
        obj = _scene_object(analysis.get("visual_objects") or [], subject)
        box = obj.get("bbox") if obj else None
        frame,layout=reframe(source,prefer_right=index%2==1,
                             zoom=1.0,text_objects=analysis.get("text_objects", []),
                             subject_box=box,foreground_mask=analysis.get("foreground_mask"),
                             return_layout=True)
        path=image_dir/f"{index+1:02d}.png"
        frame.save(path,optimize=True)
        audit("scene_source_selection", scene=index+1, requested_visual_ref=ref,
              selected_source=name, source_subject=subject, detector_object=obj,
              fallback_reason=selection_fallback, candidate_count=len(analysis.get("visual_objects") or []),
              text_regions=len(analysis.get("text_objects") or []))
        created.append({"scene":index+1,"source":name,"path":str(path),
            "size":list(frame.size),"visual_ref":ref,"source_subject":subject,
            "visual_object":obj,"selection_fallback":selection_fallback,
            "text_objects_avoided":True,"layout":layout})
    return created
