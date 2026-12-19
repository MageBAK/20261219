"""Collect a source thumbnail, generate a titled vertical thumbnail, and compare."""
import json
import os
from io import BytesIO
from pathlib import Path
import re
import sys
import subprocess
from urllib.request import Request, urlopen

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from .progress import log, audit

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
            candidate = re.sub(r"\b([A-Za-z0-9]+) s\b", r"\1's", candidate)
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
    plan_thumbnail(source, title)


FEEDBACK_PATH = Path("thumbnail-feedback/feedback.json")
LAST_THUMBNAIL_PROMPT = ""


def read_thumbnail_feedback(video_id):
    if not video_id or not FEEDBACK_PATH.exists():
        return {}
    try:
        data = json.loads(FEEDBACK_PATH.read_text(encoding="utf-8"))
        return data if data.get("video_id") == video_id else {}
    except (OSError, ValueError):
        return {}


def refine_thumbnail_prompt(prompt, feedback):
    """Remove repeated optional cues while retaining the main subject."""
    parts = [p.strip() for p in str(prompt).split(",") if p.strip()]
    present = {str(x).casefold() for x in feedback.get("present", [])}
    weak = {str(x).casefold() for x in feedback.get("weak", [])}
    kept, seen = [], set()
    for index, part in enumerate(parts):
        key = part.casefold()
        if key in seen or (index > 0 and key in present):
            continue
        if index > 0 and key in weak and key in {
            "foreground framing", "directional lighting", "cinematic rim light", "deep focus"
        }:
            continue
        kept.append(part)
        seen.add(key)
    result = ", ".join(kept)
    if feedback:
        audit("thumbnail_prompt_refinement", previous=prompt, present=sorted(present),
              weak=sorted(weak), refined=result)
    return result


def source_visual_anchor(source, brief):
    """Prefer explicitly named physical subjects, including multiword objects."""
    candidates = (
        "diving bell", "space station", "race car", "referee whistle", "computer chip",
        "electric guitar", "steam locomotive", "suspension bridge", "camera lens",
        "robot arm", "satellite", "submarine", "airplane", "motorcycle", "telescope",
        "whistle", "guitar", "microphone", "robot", "drone", "engine", "vehicle",
        "cat", "dog", "horse", "bird", "volcano", "building",
    )
    for text in (str(source.get("title") or ""), brief):
        for phrase in candidates:
            if re.search(r"\b" + re.escape(phrase) + r"\b", text, re.I):
                return phrase
    return ""


def anchor_thumbnail_subject(prompt, anchor, source_text):
    if not anchor or re.search(r"\b" + re.escape(anchor) + r"\b", prompt, re.I):
        return prompt
    if anchor == "diving bell" and not re.search(r"\bdivers?\b", source_text, re.I):
        return "large diving bell descending underwater, submerged ruins, riveted metal hull"
    return f"large {anchor} in foreground, {prompt}"




def evaluate_thumbnail_feedback(image, video_id, effective_prompt):
    """Estimate relative cue visibility with CLIP for the next matching video run."""
    if not video_id or not effective_prompt:
        return
    try:
        import gc
        import torch
        from transformers import CLIPModel, CLIPTokenizerFast

        phrases = [p.strip(" .") for p in effective_prompt.split(",")
                   if len(p.strip().split()) >= 2 and p.strip().lower() != "no text"]
        phrases = list(dict.fromkeys(phrases))[:12]
        if len(phrases) < 3:
            return
        PIPELINES.clear()
        gc.collect()
        model_id = "openai/clip-vit-base-patch32"
        model = CLIPModel.from_pretrained(model_id, local_files_only=True, use_safetensors=False).eval()
        tokenizer = CLIPTokenizerFast.from_pretrained(model_id, local_files_only=True)
        inputs = tokenizer([f"a detailed image of {p}" for p in phrases],
                           padding=True, truncation=True, return_token_type_ids=False, return_tensors="pt")
        import numpy as np
        # CLIP's RGB normalization after a centered square crop.
        crop = ImageOps.fit(image.convert("RGB"), (224, 224), Image.Resampling.BICUBIC)
        pixels = torch.from_numpy(np.array(crop, dtype=np.float32)).permute(2, 0, 1).unsqueeze(0) / 255.0
        mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
        std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
        pixels = (pixels - mean) / std
        with torch.inference_mode():
            scores = model(pixel_values=pixels, **inputs).logits_per_image[0].tolist()
        ranked = sorted(zip(phrases, scores), key=lambda item: item[1], reverse=True)
        count = max(1, len(ranked) // 3)
        data = {"video_id": video_id, "method": "relative CLIP similarity",
                "present": [p for p, _ in ranked[:count]],
                "weak": [p for p, _ in ranked[-count:]],
                "scores": {p: round(score, 3) for p, score in ranked}}
        FEEDBACK_PATH.parent.mkdir(parents=True, exist_ok=True)
        FEEDBACK_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        audit("thumbnail_visual_feedback", **data)
        log("THUMBNAIL | visual feedback saved for next matching run")
    except Exception as exc:
        import traceback
        audit("thumbnail_feedback_error", error=type(exc).__name__, traceback=traceback.format_exc())
        log(f"WARN | visual feedback | {type(exc).__name__}; details in prompt audit")


def thumbnail_subject_fallback(brief):
    """Prefer a concrete source sentence over promotional title copy."""
    sentences = [p.strip(" ,.!?") for p in re.split(r"[.!?]+\s*", brief) if p.strip(" ,.!?")]
    concrete = re.compile(r"\b(bell|diver|ruins|arch|car|person|people|animal|cat|dog|device|"
                          r"machine|phone|building|vehicle|food|player|athlete|instrument|forest|city)\b", re.I)
    chosen = next((p for p in sentences if concrete.search(p)), sentences[0] if sentences else brief)
    chosen = re.sub(r"^(let|get ready to)\s+", "", chosen, flags=re.I)
    chosen = re.split(r"\b(and take you|filled with untold|for more|subscribe)\b", chosen, maxsplit=1, flags=re.I)[0]
    return " ".join(chosen.split()[:22]).strip(" ,.")


def plan_thumbnail(source, title):
    from .plan import generate
    brief = visual_brief(source)
    feedback = read_thumbnail_feedback(source.get("video_id"))
    anchor = source_visual_anchor(source, brief)
    prompt = thumbnail_subject_fallback(brief)
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            system = os.environ.get("SHORTS_THUMBNAIL_PROMPT") or (
                "Describe one source-consistent vertical thumbnail as one short English visual phrase. "
                "Use 12 to 22 words: one dominant foreground subject, visible action, setting, distinctive material. "
                "Frame the main subject large and close with a clear silhouette; keep background secondary. "
                "Use the explicitly named source object when provided. Do not invent people or creatures. "
                "For objects use believable proportions and depth. Avoid title copy, abstract claims, "
                "text and labels. Return only the phrase on one line, without JSON. "
                "If feedback exists, retain the subject, rephrase weak cues as visible details, "
                "and add source-consistent details without repeating strong cues.")
            raw = generate(system, {"thumbnail_title": title, "description": brief,
                                    "source_subject": anchor,
                                    "visual_feedback": {k: feedback.get(k, []) for k in ("present", "weak")}},
                           100, partial=True)
            candidate = raw.strip().splitlines()[0].strip(' "`') if raw.strip() else ""
            candidate = re.split(r"[.!?](?:\s|$)", candidate, maxsplit=1)[0]
            candidate = re.sub(r"^(prompt|description)\s*:\s*", "", candidate, flags=re.I)
            if 6 <= len(candidate.split()) <= 32 and re.search(r"[A-Za-z]{3}", candidate):
                prompt = candidate
        except Exception as exc:
            log(f"WARN | thumbnail direction | {type(exc).__name__}; using source details")
    prompt = anchor_thumbnail_subject(prompt, anchor, brief + " " + str(source.get("title", "")))
    prompt = refine_thumbnail_prompt(prompt, feedback)
    (OUT / "thumbnail_plan.json").write_text(json.dumps(
        {"title": title, "source_brief": brief, "visual_prompt": prompt,
         "visual_feedback": feedback}, ensure_ascii=False, indent=2), encoding="utf-8")
    log("THUMBNAIL | art direction ready")


def valid_english(text, source):
    from .plan import related
    words = re.findall(r"[A-Za-z]+", text or "")
    common = {"the", "a", "an", "and", "to", "of", "in", "is", "for", "with", "you", "that", "it"}
    return (len(words) >= 30 and sum(len(w) >= 3 for w in words) / len(words) >= 0.70
            and len(set(w.lower() for w in words)) / len(words) >= 0.40
            and len(set(w.lower() for w in words) & common) >= 3
            and related(text, source.get("title", "")))


def visual_brief(source):
    """Extract visual details without promotional copy or title-card wording."""
    description = re.sub(r"https?://\S+", "", str(source.get("description") or ""))
    description = " ".join(description.split())
    sentences = re.split(r"(?<=[.!?])\s+", description)
    details = []
    for sentence in sentences:
        if re.search(r"\b(get .+ here|subscribe|follow us|coming (early|soon|in|on)|available (on|in))\b", sentence, re.I):
            continue
        sentence = re.sub(r"[‘“][^’”]*[’”]", "", sentence)
        sentence = re.sub(r"^(Get ready to|Let)\s+", "", sentence, flags=re.I)
        sentence = re.sub(r"\s+", " ", sentence).strip(" ,.!?")
        if sentence:
            details.append(sentence)
    return ". ".join(details[:3])[:600] or str(source.get("title") or "a cinematic scene")


def visual_focus(line, brief, number):
    """Pair fragments with the most relevant complete source detail."""
    stop = set("the a an to of in on and or with for it you your this that is are be into here look at get let".split())
    def terms(value):
        return {w for w in re.findall(r"[a-z]{3,}", value.lower()) if w not in stop}
    details = [x.strip(" .") for x in re.split(r"[.!?]\s+", brief) if x.strip(" .")]
    if not details:
        return brief
    query = terms(line)
    ranked = sorted(enumerate(details), key=lambda item: (
        len(query & terms(item[1])), -abs(item[0] - (number * len(details) // 6))))
    return ranked[-1][1]


# One palette per video, with category-appropriate rendering.
ATMOSPHERE = {
    "1": "warm amber, muted indigo", "2": "cool blue, warm amber",
    "10": "deep crimson, warm gold", "15": "warm golden, soft cream",
    "17": "vivid green, warm sunlight", "19": "golden highlights, cool shadows",
    "20": "cinematic contrast, balanced colors", "22": "soft daylight, warm neutrals",
    "23": "bright primary colors, warm highlights", "24": "warm gold, deep violet",
    "25": "neutral gray, cool blue", "26": "clean cream, soft blue",
    "27": "clear daylight, neutral tones", "28": "cool cyan, warm amber",
    "29": "muted green, warm daylight",
}
RENDER_STYLE = {
    "1": "cinematic film still", "2": "automotive photography",
    "10": "studio photography", "15": "natural animal photography",
    "17": "sports editorial photography", "19": "travel photography",
    "20": "cinematic game concept art", "22": "candid photography",
    "23": "theatrical photography", "24": "backstage photography",
    "25": "documentary photography", "26": "product photography",
    "27": "clear editorial photography", "28": "technical macro photography",
    "29": "documentary photography",
}
SCENE_FRAMING = (
    "wide establishing shot, layered foreground, deep perspective",
    "dynamic extreme close-up, dramatic low angle, shallow depth of field",
)


def shared_atmosphere(category, context):
    palettes = (
        (r"\b(underwater|ocean|submerged|diving|abyss)\b", "abyssal turquoise, warm amber"),
        (r"\b(sunset|golden hour|sunrise)\b", "warm gold, cool blue"),
        (r"\b(neon|cyberpunk)\b", "electric cyan, magenta"),
        (r"\b(snow|ice|winter)\b", "icy blue, warm highlights"),
        (r"\b(night|nocturnal)\b", "deep blue, warm amber"),
    )
    for pattern, anchor in palettes:
        if re.search(pattern, context, re.I):
            return anchor
    return ATMOSPHERE.get(str(category), "balanced natural colors")


# Visual nouns used only for a source-grounded fallback when the model emits noise.
VISUAL_HEADS = set("""
person people woman man child player athlete referee runner cyclist dancer singer musician
pet dog cat bird horse animal wildlife
car cars vehicle vehicles truck bus train aircraft boat ship raft bell submersible
phone smartphone computer laptop chip circuit screen camera microphone guitar piano drum
food meal dish bread cake fruit vegetables coffee cup pan kitchen
building buildings tower towers ruins gate gates bridge tunnel city street stadium stage
water ocean sea forest mountain mountains beach desert snow ice sky clouds
puzzle puzzles mechanism machine engine robot game controller console
book books classroom board microscope telescope experiment laboratory
document documents ballot podium flag gavel crowd protest
""".split())
VISUAL_STOP = set("""
the a an and or of to from into with on in at for by through that this these those
your you our their its is are was were be been being it take takes let get ready
upcoming new next first second third untold hopeful perilous exciting amazing
""".split())


def valid_scene_prompt(value):
    if not isinstance(value, str):
        return False
    words = re.findall(r"[A-Za-z]+", value.lower())
    content = [word for word in words if len(word) >= 3 and word not in VISUAL_STOP]
    return (6 <= len(words) <= 25 and len(content) >= 4
            and len(set(content)) >= 4
            and not re.search(r"[\d*{}|<>]", value))


def source_visual_anchors(brief, title):
    tokens = re.findall(r"[A-Za-z]+(?:-[A-Za-z]+)?", f"{brief}. {title}")
    anchors = []
    for i, token in enumerate(tokens):
        if token.lower() not in VISUAL_HEADS:
            continue
        start = i
        while start > 0 and i - start < 2:
            previous = tokens[start-1].lower()
            if previous in VISUAL_STOP or previous in VISUAL_HEADS:
                break
            if previous.endswith(("ing", "ed")) and previous not in {"sunken", "rusted", "cracked", "glowing", "diving", "gaming", "flying"}:
                break
            start -= 1
        phrase = " ".join(tokens[start:i+1])
        if phrase.casefold() not in {x.casefold() for x in anchors}:
            anchors.append(phrase)
    return anchors


def source_scene_subjects(contexts, brief, title):
    anchors = source_visual_anchors(brief, title)
    if not anchors:
        return [brief or title for _ in contexts]
    used = {anchor: 0 for anchor in anchors}
    subjects = []
    for context in contexts:
        query = set(re.findall(r"[a-z]+", context.lower())) - VISUAL_STOP
        def score(anchor):
            terms = set(re.findall(r"[a-z]+", anchor.lower()))
            return 2 * len(query & terms) - 1.25 * used[anchor]
        chosen = max(anchors, key=score)
        used[chosen] += 1
        subjects.append(chosen)
    return subjects


def object_render_cues(subject):
    """Use physical rendering cues for recognizable solid objects."""
    patterns = (
        (r"\b(car|vehicle|truck|motorcycle|aircraft|train|boat)\b",
         "curved bodywork, clear panel seams, environment reflections"),
        (r"\b(machine|machinery|engine|robot|chip|circuit|device|phone|computer|bell|submersible|structure)\b",
         "machined edges, visible bevels, material-specific reflections"),
        (r"\b(tool|object|product|bottle|glass|metal|sculpture|artifact|furniture|camera)\b",
         "solid geometry, material-specific reflections, fine surface texture"),
    )
    for pattern, cues in patterns:
        if re.search(pattern, str(subject), re.I):
            return ("physically based 3D rendering, " + cues +
                    ", realistic light falloff, contact shadows where surfaces meet")
    return ""


def material_cues(subject, category):
    """Select surface and lighting cues appropriate to the scene."""
    cues = (
        (r"\b(underwater|ocean|diving|submerged|submersible|bell)\b",
         "wet riveted metal, glass reflections, drifting bubbles"),
        (r"\b(car|vehicle|truck|engine|motorcycle)\b",
         "glossy paint, brushed metal, reflected street light"),
        (r"\b(dog|cat|horse|pet|animal|bird)\b",
         "fine fur and feather detail, soft rim lighting"),
        (r"\b(food|meal|bread|cake|coffee|dish)\b",
         "tactile food textures, warm directional highlights"),
        (r"\b(phone|chip|computer|circuit|robot)\b",
         "machined surfaces, reflective glass, cool specular highlights"),
    )
    for pattern, detail in cues:
        if re.search(pattern, subject, re.I):
            return detail
    return {
        "20": "detailed surfaces, atmospheric depth, cinematic rim light",
        "28": "precise surface detail, directional highlights, reflective materials",
        "26": "tactile materials, soft directional highlights, crisp texture",
    }.get(str(category), "natural surface detail, dimensional lighting, subtle reflections")


def compress_tokens(text):
    # Keep spatial relationships and actions intact.
    cleaned = re.sub(r"\b(a|an|the)\b", " ", str(text), flags=re.I)
    cleaned = re.sub(r"\s*,\s*", ", ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip(" ,.")


def assemble_scene_prompt(subject, position, anchor, category=None):
    dense = " ".join(compress_tokens(subject).split()[:22]).strip(" ,.")
    framing = ("wide establishing view, layered foreground, deep perspective"
               if position == "before" else
               "dynamic close-up, deep focus, detailed surroundings")
    style = RENDER_STYLE.get(str(category), "cinematic photography")
    rendering = ("intricate concept art, volumetric god rays, UE5 octane render"
                 if str(category) == "20" else "crisp textures, dimensional lighting")
    return (f"{dense}, {framing}, {material_cues(dense, category)}, "
            f"{anchor}, {style}, {rendering}, deep focus, crisp textures, no text")


def plan_scene_images(source, title):
    from .plan import NARRATION, SCENE_GEN_PROMPT, generate, usable_narration, fallback_narration, read_object
    from .timing import scene_segments
    narration = ""
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            raw = generate(os.environ.get("SHORTS_NARRATION_PROMPT") or NARRATION,
                           {"title": title, "description": source.get("description", "")[:1500]},
                           800, partial=True)
            narration = usable_narration(raw)
        except Exception as exc:
            log(f"WARN | narration | {type(exc).__name__}")
    fallback = fallback_narration(source)
    if (not valid_english(narration, source)
            or (len(narration.split()) < 100 and len(narration.split()) < len(fallback.split()))):
        log("WARN | invalid or short narration; using source description")
        narration = fallback
    log(f"NARRATION | {len(narration.split())} words | target 150–170")
    if len(narration.split()) < 110:
        log("WARN | narration may be shorter than 30 seconds at fast TTS speed")
    segments = scene_segments(narration, 6)
    lines = [segment["text"] for segment in segments]
    brief = visual_brief(source)
    # Resolve fragments using their complete spoken sentence.
    sentences = re.split(r"(?<=[.!?])\s+", narration)
    spans, offset = [], 0
    for sentence in sentences:
        end = offset + len(sentence.split())
        spans.append((offset, end, sentence))
        offset = end
    contexts = [" ".join(sentence for start, end, sentence in spans
                         if start < segment["word_end"] and end > segment["word_start"])
                or segment["text"] for segment in segments]
    focuses = [visual_focus(context, brief, i) for i, context in enumerate(contexts)]
    subjects = source_scene_subjects(contexts, brief, title)
    selection = ["source"] * 6
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            schema = {"type": "object", "properties": {
                "scenes": {"type": "array", "minItems": 6, "maxItems": 6,
                           "items": {"type": "object", "properties": {"prompt": {"type": "string"}},
                                     "required": ["prompt"], "additionalProperties": False}}},
                "required": ["scenes"], "additionalProperties": False}
            raw = generate(
                os.environ.get("SHORTS_PLAN_PROMPT") or SCENE_GEN_PROMPT,
                {"title": title, "description": brief, "scene_lines": lines,
                 "sentence_context": contexts},
                900, response_schema=schema)
            values = read_object(raw).get("scenes", [])
            if isinstance(values, list) and len(values) == 6:
                seen = set()
                for i, value in enumerate(values):
                    prompt = value.get("prompt", "") if isinstance(value, dict) else ""
                    signature = str(prompt).strip().casefold()
                    if valid_scene_prompt(prompt) and signature not in seen:
                        subjects[i] = prompt.strip()
                        selection[i] = "model"
                        seen.add(signature)
                rejected = selection.count("source")
                if rejected:
                    log(f"WARN | visual plan | {rejected}/6 invalid or repeated; using source cues")
            else:
                log("WARN | scene plan incomplete | using source-based visual prompts")
        except Exception as exc:
            log(f"WARN | scene prompts | {type(exc).__name__}")
    anchor = shared_atmosphere(source.get("category_id"), f"{title} {brief}")
    prompts = [assemble_scene_prompt(subject, "before" if i % 2 == 0 else "after", anchor,
                                     source.get("category_id"))
               for i, subject in enumerate(subjects)]
    scenes = [{"number": i+1, "reference_capture": i//2+1,
               "position": "before" if i % 2 == 0 else "after",
               "narration": lines[i], "prompt": prompts[i],
               "visual_subject": subjects[i],
               "selection": selection[i]} for i in range(6)]
    (OUT / "scene_plan.json").write_text(json.dumps(
        {"narration": narration, "thumbnail_visual": brief, "top_hook": thumbnail_text(title).upper(),
         "scenes": scenes},
        ensure_ascii=False, indent=2), encoding="utf-8")
    log("SCENES | six images planned from source and narration")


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
    """Use a short subject phrase rather than clipping the opening of a sentence."""
    words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", str(title))
    if not words:
        return "UNTITLED"
    # Preserve a named subject before a title separator when it is concise.
    head = re.split(r"\s*[:|—–]\s*|\s+-\s+", str(title), maxsplit=1)[0]
    head_words = re.findall(r"[A-Za-z0-9]+(?:['’-][A-Za-z0-9]+)*", head)
    if 1 <= len(head_words) <= 4 and head != str(title):
        return " ".join(head_words)
    for index, word in enumerate(words[1:], 1):
        if word.lower() in {"dives", "reveals", "explores", "shows", "changes", "opens"}:
            if 1 <= index <= 4:
                return " ".join(words[:index])
            break
    fillers = {"a", "an", "the", "into", "of", "to", "in", "on", "and", "with",
               "dives", "reveals", "explores", "shows", "how", "why", "is", "are"}
    keywords = [word for word in words if word.lower() not in fillers]
    return " ".join((keywords or words)[:3])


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
REFERENCE_CACHE = {}


def prepare_reference(image, thumbnail=False):
    """Keep the source palette while suppressing lettering on title cards."""
    key = (id(image), thumbnail)
    if key in REFERENCE_CACHE:
        return REFERENCE_CACHE[key]
    clean = trim_letterbox(image)
    has_text = thumbnail
    if not thumbnail:
        try:
            sample = ImageOps.contain(clean, (640, 640), Image.Resampling.LANCZOS)
            data = BytesIO()
            sample.save(data, format="PNG")
            result = subprocess.run(["tesseract", "stdin", "stdout", "--psm", "11", "tsv"],
                                    input=data.getvalue(), capture_output=True, timeout=15, check=True)
            words = []
            for row in result.stdout.decode("utf-8", errors="replace").splitlines()[1:]:
                fields = row.split("\t")
                if len(fields) >= 12:
                    try:
                        if float(fields[10]) >= 50 and len(re.findall(r"[A-Za-z]", fields[11])) >= 3:
                            words.append(fields[11])
                    except ValueError:
                        pass
            has_text = bool(words)
        except (OSError, subprocess.SubprocessError):
            has_text = True
    reference = ImageOps.fit(clean, (576, 1024), method=Image.Resampling.LANCZOS)
    if has_text:
        # Suppress source lettering while retaining broad thumbnail shapes.
        reduced = (288, 512) if thumbnail else (24, 42)
        blur = 4 if thumbnail else 12
        reference = reference.resize(reduced, Image.Resampling.BOX)
        reference = reference.resize((576, 1024), Image.Resampling.BICUBIC).filter(ImageFilter.GaussianBlur(blur))
    log(f"REFERENCE | {'palette' if has_text else 'full image'}")
    REFERENCE_CACHE[key] = (reference, has_text)
    return reference, has_text


def fit_clip_prompt(tokenizer, prompt, preserve_layers=False):
    limit = min(77, tokenizer.model_max_length)
    suffix = ", no text" if prompt.endswith(", no text") else ""
    body = prompt[:-len(suffix)] if suffix else prompt

    def fits(value):
        return len(tokenizer(value, add_special_tokens=True, truncation=False,
                             verbose=False)["input_ids"]) <= limit

    if fits(prompt):
        return prompt
    groups = [group.strip(" ,.") for group in body.split(",") if group.strip(" ,. ")]
    if preserve_layers and len(groups) >= 5:
        # Trim long groups first so the later layers survive the CLIP limit.
        words = [group.split() for group in groups]
        while True:
            candidate = ", ".join(" ".join(group) for group in words if group) + suffix
            if fits(candidate):
                return candidate
            eligible = [i for i, group in enumerate(words) if len(group) > (3 if i < 5 else 1)]
            if not eligible:
                break
            longest = max(eligible, key=lambda i: len(words[i]))
            words[longest].pop()
    words = body.split()
    while words:
        candidate = " ".join(words).rstrip(" ,.") + suffix
        if fits(candidate):
            return candidate
        words.pop()
    return ""


def fit_thumbnail_prompt(tokenizer, prompt):
    """Keep complete visual clauses within the actual CLIP token budget."""
    limit = min(77, tokenizer.model_max_length)
    def fits(text):
        return len(tokenizer(text, add_special_tokens=True, truncation=False,
                             verbose=False)["input_ids"]) <= limit
    clauses = [p.strip(" ,.") for p in prompt.split(",") if p.strip(" ,.")
               and p.strip().lower() != "no text"]
    kept = []
    for clause in clauses:
        candidate = ", ".join(kept + [clause, "no text"])
        if fits(candidate):
            kept.append(clause)
        elif not kept:
            words = clause.split()
            while words and not fits(" ".join(words) + ", no text"):
                words.pop()
            if words:
                kept.append(" ".join(words))
    return ", ".join(kept + ["no text"])


def thumbnail_palette(image):
    """Extract broad color names without transferring source lettering or shapes."""
    if image is None:
        return ""
    import colorsys
    from collections import Counter
    colors = Counter()
    sample = image.convert("RGB").resize((64, 64), Image.Resampling.BOX)
    raw = sample.tobytes()
    for r, g, b in zip(raw[0::3], raw[1::3], raw[2::3]):
        h, sat, value = colorsys.rgb_to_hsv(r / 255, g / 255, b / 255)
        if sat < 0.22 or value < 0.12:
            continue
        names = ("red", "orange", "gold", "green", "teal", "blue", "violet", "magenta")
        boundaries = (0.04, 0.10, 0.19, 0.43, 0.56, 0.72, 0.86, 0.96)
        name = next((names[i] for i, bound in enumerate(boundaries) if h < bound), "red")
        colors[("deep " if value < 0.5 else "") + name] += 1
    return ", ".join(name for name, _ in colors.most_common(2))


def generate_background(title, original, scene=0, thumbnail_label=None, category=None, anchor=None,
                        reference_prepared=False, reference_info=None, seed=None, feedback=None):
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
    from .assets import SD_MODEL
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = os.environ.get("SD_MODEL", SD_MODEL)
    if thumbnail_label:
        subject = " ".join(str(title).split()[:34]).strip(" ,.")
        style = RENDER_STYLE.get(str(category), "cinematic photography")
        palette = anchor or ATMOSPHERE.get(str(category), "natural colors")
        texture = material_cues(subject, category)
        geometry = object_render_cues(subject)
        source_palette = thumbnail_palette(original)
        palette = ", ".join(part for part in (source_palette, palette) if part)
        # Put the subject and its setting first so they survive CLIP truncation.
        prompt = (f"{subject}, large foreground subject, clear silhouette, {geometry}, {texture}, "
                  "layered background, deep focus, directional lighting, "
                  f"{palette}, {style}, blank inset nameplate on central structure, no text")
        prompt = re.sub(r",\s*,", ",", prompt)
    else:
        prompt = str(title)
    if thumbnail_label and feedback:
        prompt = refine_thumbnail_prompt(prompt, feedback)
    options = {"torch_dtype": dtype, "use_safetensors": True}
    seed = 42 + int(scene) if seed is None else int(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    # Thumbnail title cards carry large logos; use their colors without copying their shapes.
    use_image_reference = original is not None and not thumbnail_label
    key = (model, device, use_image_reference)
    if key not in PIPELINES:
        if use_image_reference:
            PIPELINES[key] = StableDiffusionImg2ImgPipeline.from_pretrained(model, **options).to(device)
        else:
            PIPELINES[key] = StableDiffusionPipeline.from_pretrained(
                model, requires_safety_checker=False, **options).to(device)
        PIPELINES[key].set_progress_bar_config(disable=True)
    pipeline = PIPELINES[key]
    requested_prompt = prompt
    prompt = (fit_thumbnail_prompt(pipeline.tokenizer, requested_prompt) if thumbnail_label else
              fit_clip_prompt(pipeline.tokenizer, requested_prompt, preserve_layers=bool(scene)))
    if thumbnail_label:
        global LAST_THUMBNAIL_PROMPT
        LAST_THUMBNAIL_PROMPT = prompt
    token_count = len(pipeline.tokenizer(prompt, add_special_tokens=True,
                                        truncation=False, verbose=False)["input_ids"])
    reference, has_text = None, False
    if use_image_reference:
        if reference_prepared:
            reference = original
        else:
            reference, has_text = prepare_reference(original, thumbnail=not scene)
    strength = (0.88 if thumbnail_label else 0.84 if scene else 0.88) if reference is not None else None
    steps = 5 if reference is not None else 1
    stage = f"scene_{scene}" if scene else "thumbnail"
    audit("sd_request", stage=stage, model=model, requested_prompt=requested_prompt,
          effective_prompt=prompt, token_count=token_count,
          token_limit=min(77, pipeline.tokenizer.model_max_length),
          truncated=prompt != requested_prompt, reference_used=reference is not None,
          reference_has_text=has_text, strength=strength, steps=steps,
          guidance_scale=0.0, seed=seed, reference_info=reference_info,
          source_palette_only=bool(thumbnail_label and original is not None))
    log(f"IMAGE INPUT | {stage} | {token_count} tokens")
    if reference is not None:
        result = pipeline(prompt=prompt, image=reference, strength=strength,
                          num_inference_steps=steps, guidance_scale=0.0,
                          generator=generator).images[0]
    else:
        result = pipeline(prompt=prompt, width=576, height=1024, num_inference_steps=steps,
                          guidance_scale=0.0, generator=generator).images[0]
    return ImageOps.fit(trim_letterbox(result), SIZE, method=Image.Resampling.LANCZOS)


def engraved_nameplate(image, label):
    """Project a textured, beveled nameplate into the thumbnail plane."""
    import numpy as np
    import random

    width, height = 880, 240
    rng = np.random.default_rng(42)
    y = np.linspace(0, 1, height)[:, None]
    x = np.linspace(0, 1, width)[None, :]
    light = 1.0 + 0.26 * np.cos((y - 0.18) * np.pi * 2) - 0.15 * x
    grain = rng.normal(0, 5, (height, width)) + rng.normal(0, 2, (height, 1))
    sample = ImageOps.fit(image.convert("L"), (width, height), method=Image.Resampling.LANCZOS)
    sample = np.asarray(sample, dtype=np.float32)
    grain += (sample - sample.mean()) * 0.12
    base = np.array([65, 70, 65], dtype=np.float32)
    pixels = np.clip(light[:, :, None] * base + grain[:, :, None], 0, 255).astype("uint8")
    plate = Image.fromarray(pixels, "RGB").convert("RGBA")
    mask = Image.new("L", (width, height))
    ImageDraw.Draw(mask).rounded_rectangle((1, 1, width-2, height-2), radius=22, fill=255)
    plate.putalpha(mask)
    draw = ImageDraw.Draw(plate)
    draw.rounded_rectangle((3, 3, width-4, height-4), 20, outline="#a5a38b", width=5)
    draw.rounded_rectangle((11, 11, width-12, height-12), 15, outline="#292c29", width=4)
    draw.rounded_rectangle((20, 20, width-21, height-21), 12, outline="#888775", width=2)
    scratch = random.Random(42)
    for _ in range(85):
        sx, sy = scratch.randint(25, width-55), scratch.randint(25, height-25)
        draw.line((sx, sy, sx + scratch.randint(3, 25), sy + scratch.choice((-1, 0, 1))),
                  fill=scratch.choice(("#57594d", "#777765", "#474a40")), width=1)
    for sx, sy in ((34, 34), (width-35, 34), (34, height-35), (width-35, height-35)):
        draw.ellipse((sx-11, sy-10, sx+11, sy+12), fill="#20231f")
        draw.ellipse((sx-9, sy-10, sx+8, sy+7), fill="#898b78", outline="#b0ad91", width=2)
        draw.line((sx-5, sy+3, sx+5, sy-5), fill="#353931", width=3)

    text = " ".join(str(label).upper().split()) or "UNTITLED"
    for font_size in range(78, 15, -2):
        face = font(font_size)
        lines = wrap(draw, text, face, width-140)
        if len(lines) <= 2 and all(draw.textlength(line, font=face) <= width-140 for line in lines):
            break
    line_height = round(font_size * 1.12)
    top = (height - line_height * len(lines)) / 2
    for i, line in enumerate(lines):
        ty = top + i * line_height + line_height / 2
        draw.text((width/2+3, ty+4), line, font=face, anchor="mm", fill="#20231f",
                  stroke_width=2, stroke_fill="#20231f")
        draw.text((width/2-1, ty-2), line, font=face, anchor="mm", fill="#b8ad86")
        draw.text((width/2, ty), line, font=face, anchor="mm", fill="#bda46c",
                  stroke_width=1, stroke_fill="#77745b")

    # Select a relatively flat central surface near the requested nameplate position.
    from PIL import ImageStat
    small = image.convert("L").resize((270, 480), Image.Resampling.LANCZOS)
    edges = small.filter(ImageFilter.FIND_EDGES)
    def surface_score(top):
        box = (30, top, 240, top + 54)
        interior = (36, top + 6, 234, top + 48)
        border = ImageStat.Stat(edges.crop(box)).mean[0]
        detail = ImageStat.Stat(edges.crop(interior)).mean[0]
        return border - 0.65 * detail
    top = max((240, 258, 276, 294), key=surface_score)
    x0, y0 = SIZE[0] * 0.11, SIZE[1] * top / 480
    plate_height = SIZE[1] * 54 / 480
    quad = [(x0, y0+10), (SIZE[0]*0.89, y0-8),
            (SIZE[0]*0.88, y0+plate_height-8), (x0+8, y0+plate_height+10)]
    source = [(0, 0), (width-1, 0), (width-1, height-1), (0, height-1)]
    rows, values = [], []
    for (dx, dy), (sx, sy) in zip(quad, source):
        rows.extend(([dx, dy, 1, 0, 0, 0, -sx*dx, -sx*dy],
                     [0, 0, 0, dx, dy, 1, -sy*dx, -sy*dy]))
        values.extend((sx, sy))
    coeff = np.linalg.solve(np.asarray(rows), np.asarray(values)).tolist()
    projected = plate.transform(SIZE, Image.Transform.PERSPECTIVE, coeff, Image.Resampling.BICUBIC)
    shadow = Image.new("RGBA", SIZE, (12, 16, 13, 0))
    shadow_alpha = Image.new("L", SIZE)
    shadow_alpha.paste(projected.getchannel("A"), (3, 8))
    shadow.putalpha(shadow_alpha.filter(ImageFilter.GaussianBlur(9)).point(lambda a: int(a * 0.65)))
    canvas = Image.alpha_composite(image.convert("RGBA"), shadow)
    canvas = Image.alpha_composite(canvas, projected)
    audit("thumbnail_nameplate", label=text, quadrilateral=quad, material="brushed metal",
          method="perspective textured bevel")
    return canvas.convert("RGB")


def comparison(original, generated, titles, captures):
    board = Image.new("RGB", (1600, 1450 if captures else 1080), "#181B20")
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
    if captures:
        draw.text((45, 1090), "YOUTUBE CAPTURE CANDIDATES", font=font(24), fill="#B8C4D4")
    for position, capture in enumerate(captures):
        x = 45 + position * 510
        preview = ImageOps.contain(capture["image"], (480, 250), Image.Resampling.LANCZOS)
        board.paste(preview, (x + (480-preview.width)//2, 1130))
        label = f"CAPTURE {capture['index']}"
        label += " / MIDDLE SCENE"
        draw.text((x, 1390), label, font=font(20), fill="#FFD60A")
    board.save(OUT / "thumbnail_comparison.png")


def scene_overlay(frame, narration, hook, font_size, color):
    """Preview the persistent hook and one punctuation-free word."""
    canvas = frame.convert("RGBA")
    overlay = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(overlay)
    hook = " ".join(hook.upper().split()[:5])
    hook_size = 62
    face = font(hook_size)
    while draw.textlength(hook, font=face) > 900 and hook_size > 20:
        hook_size -= 2
        face = font(hook_size)
    width = draw.textlength(hook, font=face)
    y = round(SIZE[1] * 0.16)
    draw.rounded_rectangle((540-width/2-22, y-hook_size*.68, 540+width/2+22, y+hook_size*.68),
                           radius=12, fill="#FFD60A")
    draw.text((540, y), hook, font=face, anchor="mm", fill="#111111")
    words = ["".join(c for c in word if c.isalnum()) for word in str(narration).split()]
    words = [word.upper() for word in words if word]
    if words:
        measure = font(100)
        word = max(words, key=lambda w: measure.getlength(w))
        face = font(font_size)
        draw.text((497, round(SIZE[1]*0.648)), word, font=face, anchor="mm",
                  fill=color, stroke_width=max(3, font_size//24), stroke_fill="#161616")
    return Image.alpha_composite(canvas, overlay).convert("RGB")


def build_chained_reference(base_capture, original_thumb, prev_frame, is_after):
    """Combine source geometry, source palette and the previous uncaptioned frame."""
    size = (576, 1024)
    base = None
    if base_capture is not None:
        base, _ = prepare_reference(base_capture)
    palette = None
    if original_thumb is not None:
        palette = ImageOps.fit(trim_letterbox(original_thumb), size, method=Image.Resampling.LANCZOS)
        # Preserve colors while suppressing source thumbnail lettering.
        palette = palette.resize((24, 42), Image.Resampling.BOX).resize(size, Image.Resampling.BICUBIC)
        palette = palette.filter(ImageFilter.GaussianBlur(12))
    if base is None:
        base, palette = palette, None
    if base is None and prev_frame is not None:
        base = prev_frame.resize(size, Image.Resampling.LANCZOS)
        prev_frame = None
    if base is None:
        return None, {"mode": "text_only"}
    if palette is not None:
        base = Image.blend(base.convert("RGB"), palette.convert("RGB"), 0.20)
    previous_weight = (0.65 if is_after else 0.40) if prev_frame is not None else 0.0
    if prev_frame is not None:
        previous = prev_frame.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        base = Image.blend(base.convert("RGB"), previous, previous_weight)
    return base.convert("RGB"), {
        "mode": "chained", "base_capture": base_capture is not None,
        "source_palette": palette is not None, "previous_frame": prev_frame is not None,
        "palette_blend": 0.20 if palette is not None else 0.0,
        "previous_blend": previous_weight,
    }


def scene_sequence(original, captures, source, plan):
    directory = OUT / "scene_images"
    directory.mkdir(exist_ok=True)
    from .styles import word_font_size, style
    captions = OUT / "captioned_scenes"
    captions.mkdir(exist_ok=True)
    size = word_font_size(plan.get("narration", ""), font(100))
    hook = plan.get("top_hook") or thumbnail_text(source.get("title", "")).upper()
    color = style(source.get("category_id", 24))["color"]
    log(f"CAPTIONS | one word | size={size} | persistent hook={hook}")
    by_index = {c["index"]: c["image"] for c in captures}
    frames = []
    previous_frame = None
    for scene in plan["scenes"]:
        number = scene["number"]
        index = scene["reference_capture"]
        reference = by_index.get(index, original)
        actual_index = index if index in by_index else None
        if actual_index is not None and prepare_reference(reference)[1]:
            # Title cards contain no scene geometry. Use the nearest usable capture.
            alternatives = sorted(by_index, key=lambda n: abs(n - index))
            for alternative in alternatives:
                if not prepare_reference(by_index[alternative])[1]:
                    reference, actual_index = by_index[alternative], alternative
                    log(f"REFERENCE | scene {number} | capture {index} has text; using {alternative}")
                    break
        try:
            capture = reference if actual_index is not None else None
            chained, reference_info = build_chained_reference(
                capture, original, previous_frame, scene.get("position") == "after")
            frame = generate_background(scene["prompt"], chained, scene=number,
                                        reference_prepared=True, reference_info=reference_info)
            previous_frame = frame
            label = f"{number} / AI / REF {actual_index if actual_index is not None else 'ORIGINAL'}"
        except Exception as exc:
            previous_frame = None
            log(f"WARN | scene {number} | {type(exc).__name__}; using reference")
            if reference is None:
                continue
            frame = ImageOps.fit(trim_letterbox(reference), SIZE, method=Image.Resampling.LANCZOS)
            label = f"{number} / REFERENCE FALLBACK"
        frame.save(directory / f"{number:02d}.png")
        preview = scene_overlay(frame, scene.get("narration", ""), hook, size, color)
        preview.save(captions / f"{number:02d}.png")
        frames.append((label, preview))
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


def thumbnail_quality_score(image):
    """A local sharpness/contrast heuristic for ranking generated candidates."""
    from PIL import ImageStat
    gray = image.convert("L").resize((384, 683), Image.Resampling.LANCZOS)
    inner = (12, 12, gray.width-12, gray.height-12)
    detail = ImageStat.Stat(gray.filter(ImageFilter.FIND_EDGES).crop(inner)).mean[0]
    contrast = ImageStat.Stat(gray).stddev[0]
    histogram = gray.histogram()
    clipped = (sum(histogram[:5]) + sum(histogram[251:])) / (gray.width * gray.height)
    return detail + 0.25 * contrast - 30 * clipped


def render_stage():
    titles = json.loads((OUT / "thumbnail_title.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    plan = json.loads((OUT / "thumbnail_plan.json").read_text(encoding="utf-8"))
    original, original_url, _ = download_source(source)
    log("REFERENCE | thumbnail uses original color palette only")
    (OUT / "thumbnail_sources.json").write_text(json.dumps(
        {"original_url": original_url, "thumbnail_reference": "original_palette"}, indent=2), encoding="utf-8")
    label = thumbnail_text(titles["new_title"]).upper()
    category = source.get("category_id")
    visual = plan["visual_prompt"]
    anchor = shared_atmosphere(category, plan.get("source_brief", visual))
    seed = 42
    log("THUMBNAIL | generating one image")
    background = generate_background(visual, original, thumbnail_label=label,
                                     category=category, anchor=anchor, seed=seed,
                                     feedback=plan.get("visual_feedback"))
    audit("thumbnail_generated", seed=seed, candidates=1)
    generated = engraved_nameplate(background, label)
    generated.save(OUT / "new_thumbnail.png")
    FEEDBACK_PATH.unlink(missing_ok=True)
    evaluate_thumbnail_feedback(background, source.get("video_id"), LAST_THUMBNAIL_PROMPT)
    comparison(original, generated, titles, [])
    log(f"OUTPUT | new_thumbnail.png | seed={seed}")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["title"]:
        title_stage()
    elif sys.argv[1:] == ["render"]:
        render_stage()
    else:
        raise SystemExit("Usage: python -m shorts.thumbnail_review title|render")
