"""Collect a source thumbnail, generate a titled vertical thumbnail, and compare."""
import json
from .prompts import get_prompt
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
                "Use a specific curiosity angle supported by the supplied context. "
                "Preserve the exact spelling of proper names and official expansion titles. "
                "Never invent a new name for an expansion. Put the named subject first. "
                "Avoid generic superlatives like most hilarious ever. Preserve the specific event or contrast. "
                "For bloopers, use the named participants and the actual mishap when known.")
            raw = generate(prompt, {"title": original, "context": visual_brief(source)}, 80)
            candidate = clean_prose(raw.splitlines()[0].strip('" ')) if raw else ""
            candidate = re.sub(r"\b([A-Za-z0-9]+) s\b", r"\1's", candidate)
            if candidate and related(candidate, original):
                numbers = re.findall(r"[$£€]?\d+(?:[.,]\d+)*", original)
                if all(number in candidate for number in numbers):
                    title = candidate
                else:
                    log("TITLE | retained source numeric hooks")
        except Exception as exc:
            log(f"WARN | title generation | {type(exc).__name__}; using source title")
    if re.search(r"\bexpansion\b", original, re.I):
        base = re.split(r"\s+[-–—]\s+", original, maxsplit=1)[0].strip()
        base = re.sub(r"\b(?:expansion|reveal|trailer)\b.*$", "", base, flags=re.I).strip(" :-–—")
        if base:
            official = f"{base} Expansion"
            if not title.casefold().startswith(official.casefold()):
                context = str(source.get("description") or "")
                details = [phrase for phrase in ("sunken ruins", "hidden puzzles", "new features", "new characters", "new levels")
                           if phrase in context.casefold()]
                hook = f"Exploring {details[0].title()}" if details else "What We Know"
                title = f"{official} — {hook}"
                log("TITLE | preserved official name and expansion focus")
    if re.sub(r"\W+", "", title.casefold()) == re.sub(r"\W+", "", original.casefold()):
        base = re.split(r"\s+[-–—]\s+", original, maxsplit=1)[0].strip() or original
        title = f"{base} — A Closer Look"
        log("TITLE | source title retained; applied source-based rewrite")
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
    if not anchor:
        return prompt
    # A single named object remains the focal point even when feedback favors another cue.
    if anchor == "diving bell":
        return "a squat wide diving bell, single domed roof and round glass viewport, short cylindrical steel shell, broad circular rim, cable attached at top, underwater"
    if re.search(r"\b" + re.escape(anchor) + r"\b", prompt, re.I):
        return prompt
    return f"single large {anchor} in foreground, {prompt}"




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
                 "Use only the title and relevant opening context. Ignore sponsorships and unrelated products. " +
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
    """Use the opening source context and exclude later sponsor and channel copy."""
    title = str(source.get("title") or "").strip()
    description = str(source.get("description") or "")
    paragraphs = re.split(r"\n\s*\n", description)
    details = []
    for paragraph in paragraphs[:2]:
        if re.search(r"https?://|www\.|@|#|\bsponsor|\bmerch\b|\bsubscribe\b|\bdiscount\b|\bpartner\b|\bshop\b", paragraph, re.I):
            continue
        for sentence in re.split(r"(?<=[.!?])\s+", paragraph.strip()):
            if sentence and not re.search(r"\b(buy|coupon|store|available at|find them at)\b", sentence, re.I):
                details.append(" ".join(sentence.split()))
    return ". ".join(details[:2]).strip(" .")[:400] or title or "a cinematic scene"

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
    """Put the subject first and keep the rendering instructions compact."""
    subject = re.sub(r"\b(?:text|graphic|lettering|words)\s+(?:reading|saying|with the words).*?(?:[.!?]|$)",
                     "", str(subject), flags=re.I)
    subject = re.sub(r'["“][^"”]*["”]', "", subject)
    subject = re.sub(r"\s+", " ", subject).strip(" ,.")
    words = subject.split()
    if len(words) > 35:
        clauses = re.split(r"[,.;]\s*", subject)
        kept = []
        for clause in clauses:
            if len((" ".join(kept) + " " + clause).split()) > 35:
                break
            if clause.strip():
                kept.append(clause.strip())
        subject = ", ".join(kept) if kept else " ".join(words[:35])
    framing = "wide shot" if position == "before" else "close-up"
    cartoon = bool(re.search(r"\b(cartoon|illustration|animated|2D)\b", subject, re.I))
    style = "flat 2D cartoon, bold outlines, original palette" if cartoon else RENDER_STYLE.get(str(category), "realistic photography")
    palette = "" if cartoon else f", {anchor}"
    return f"{subject}, {framing}, {style}{palette}, sharp focus, no text, no watermark"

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


def short_thumbnail_hook(text, fallback=""):
    """Accept complete short hooks; never slice a word or unfinished phrase."""
    trailing = {"a", "an", "the", "her", "his", "their", "with", "and", "or", "to", "of", "in", "on"}
    for value in (text, fallback):
        phrase = " ".join(str(value or "").strip(" \"'.,:;!?").split())
        words = phrase.split()
        if 2 <= len(words) <= 4 and len(phrase) <= 20 and words[-1].casefold() not in trailing:
            return phrase.upper()
        names = re.search(r"\b([A-Z][a-z]+) and ([A-Z][a-z]+)\b", phrase)
        if names and len(names.group()) <= 20:
            return names.group().upper()
    return "CLOSER LOOK"

def thumbnail_text(title):
    """Use a short subject phrase rather than clipping the opening of a sentence."""
    names = re.search(r"\b([A-Z][a-z]+) and ([A-Z][a-z]+)\b", str(title))
    if names:
        return f"{names.group(1)} & {names.group(2)}"
    money = re.search(r"[$£€]\d+(?:[.,]\d+)*\s+(?:every|per)\s+second\b", str(title), re.I)
    if money:
        return re.sub(r"\s+(?:every|per)\s+", " PER ", money.group(), flags=re.I).upper()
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


def fit_visual_prompt(tokenizer, prompt, suffix):
    """Use the actual CLIP tokenizer, reserving space for essential suffixes."""
    limit = min(77, tokenizer.model_max_length)
    def fits(value):
        return len(tokenizer(value, add_special_tokens=True, truncation=False,
                             verbose=False)["input_ids"]) <= limit
    clauses, seen = [], set()
    for part in str(prompt).split(","):
        part = part.strip(" ,.")
        key = part.casefold()
        if part and key not in seen and key not in {"no text", "no watermark"}:
            clauses.append(part)
            seen.add(key)
    def joined(parts):
        return ", ".join(parts + suffix)
    while len(clauses) > 1 and not fits(joined(clauses)):
        clauses.pop()
    if clauses and not fits(joined(clauses)):
        words = clauses[0].split()
        while words and not fits(joined([" ".join(words)])):
            words.pop()
        clauses = [" ".join(words)] if words else []
    result = joined(clauses)
    return result if fits(result) else ""


def fit_clip_prompt(tokenizer, prompt, preserve_layers=False):
    return fit_visual_prompt(tokenizer, prompt, ["no text", "no watermark"])


def fit_thumbnail_prompt(tokenizer, prompt, allow_text=False):
    if allow_text:
        return fit_visual_prompt(tokenizer, prompt, [])
    return fit_visual_prompt(tokenizer, prompt, ["no text", "no watermark"])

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


def embedded_portrait(image):
    """Locate a sharp portrait inset surrounded by blurred landscape side panels."""
    if image is None or image.width < image.height * 1.2:
        return None
    import numpy as np
    clean = trim_letterbox(image)
    sample = np.asarray(clean.convert("RGB").resize((640, 360)), dtype=np.float32)
    h, w = sample.shape[:2]
    expected = w * clean.height * 9 / (16 * clean.width)
    left_guess, right_guess = (w - expected) / 2, (w + expected) / 2
    # Measure vertical discontinuities over most of the image height.
    edges = np.abs(sample[:, 1:] - sample[:, :-1]).mean(axis=(0, 2))
    def locate(guess):
        lo, hi = max(5, int(guess - w * .045)), min(w - 6, int(guess + w * .045))
        index = lo + int(np.argmax(edges[lo:hi]))
        nearby = np.concatenate((edges[index-16:index-3], edges[index+4:index+17]))
        baseline = float(np.median(nearby))
        return index + 1, float(edges[index]), baseline
    left, le, lb = locate(left_guess)
    right, re_, rb = locate(right_guess)
    if min(le, re_) < 5 or le < 1.8 * max(lb, 1) or re_ < 1.8 * max(rb, 1):
        return None
    if abs((right - left) - expected) > expected * .14:
        return None
    clean = trim_letterbox(image)
    x0, x1 = round(left / w * clean.width), round(right / w * clean.width)
    return clean.crop((x0, 0, x1, clean.height))


def is_logo_card(image):
    """Identify a smooth border surrounding a concentrated central graphic."""
    if image is None or embedded_portrait(image) is not None:
        return False
    sample = trim_letterbox(image).convert("L").resize((192, 108), Image.Resampling.BILINEAR)
    edges = sample.filter(ImageFilter.FIND_EDGES)
    from PIL import ImageStat
    border = [edges.crop((3, 3, 22, 105)), edges.crop((170, 3, 189, 105))]
    edge_level = sum(ImageStat.Stat(p).mean[0] for p in border) / 2
    center_level = ImageStat.Stat(edges.crop((55, 14, 137, 94))).mean[0]
    return edge_level < 8 and center_level > max(5, edge_level * 2.5)


def restore_logo_relief(image, original):
    """Retain the source graphic's contours and add a shallow embossed edge."""
    import numpy as np
    from PIL import ImageChops

    source = ImageOps.fit(trim_letterbox(original).convert("RGB"), (576, 576),
                          method=Image.Resampling.LANCZOS)
    rgb = np.asarray(source, dtype=np.float32)
    blend = np.linspace(0, 1, 576, dtype=np.float32)[None, :, None]
    background = rgb[:, :8].mean(axis=1)[:, None, :] * (1-blend) + rgb[:, -8:].mean(axis=1)[:, None, :] * blend
    # Emboss only brighter source ink. Dark gradients and shadows are background.
    weights = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luminance = rgb @ weights
    background_luminance = background @ weights
    contrast = luminance - background_luminance
    border = np.concatenate((contrast[:, :24], contrast[:, -24:]), axis=1)
    threshold = max(24.0, float(np.percentile(border, 98)) + 12)
    alpha = np.clip((contrast - threshold) / 20, 0, 1)
    # Keep illumination and the outer canvas outside the relief mask.
    yy, xx = np.mgrid[0:576, 0:576]
    bounds = (np.clip((xx - 35) / 24, 0, 1) * np.clip((541 - xx) / 24, 0, 1)
              * np.clip((yy - 58) / 24, 0, 1) * np.clip((526 - yy) / 24, 0, 1))
    alpha *= bounds
    mask = Image.fromarray((alpha * 255).astype("uint8"), "L").resize((1080, 1080), Image.Resampling.LANCZOS)
    source = source.resize((1080, 1080), Image.Resampling.LANCZOS).convert("RGBA")
    layer = Image.new("RGBA", SIZE)
    layer.paste(source, (0, 420))
    full = Image.new("L", SIZE)
    full.paste(mask, (0, 420))
    # Keep the source lighting continuous to the frame edges; diffusion may shift the logo.
    source_canvas = prepare_thumbnail_structure(original).resize(SIZE, Image.Resampling.LANCZOS).convert("RGBA")
    canvas = source_canvas.copy()
    # A small blend in the lower background retains generated texture without
    # introducing a second logo or altering the upper light gradient.
    blend_mask = Image.new("L", SIZE)
    for row in range(1536, SIZE[1]):
        opacity = round(28 * (row - 1536) / (SIZE[1] - 1536))
        ImageDraw.Draw(blend_mask).line((0, row, SIZE[0], row), fill=opacity)
    canvas = Image.composite(image.convert("RGBA"), canvas, blend_mask)
    for offset in range(12, 0, -1):
        shade = Image.new("RGBA", SIZE, (24, 45, 45, 255))
        shade.putalpha(ImageChops.offset(full, offset, offset))
        canvas = Image.alpha_composite(canvas, shade)
    layer.putalpha(full)
    canvas = Image.alpha_composite(canvas, layer)
    rim = ImageChops.subtract(full, ImageChops.offset(full, 2, 3))
    highlight = Image.new("RGBA", SIZE, (255, 241, 203, 255))
    highlight.putalpha(rim.point(lambda p: int(p * 0.65)))
    canvas = Image.alpha_composite(canvas, highlight)
    audit("thumbnail_logo_relief", threshold=round(threshold, 2), depth_px=12)
    return canvas.convert("RGB")


def additional_thumbnail_phrase(title):
    """Prefer a new hook after the headline's action when a logo is already present."""
    match = re.search(r"\b(?:into|reveals|explores|uncovers|unlocks|shows)\s+(.+)", str(title), re.I)
    if match:
        words = re.findall(r"[A-Za-z]+(?:['’]s)?", match.group(1))
        words = [word for word in words if not word.lower().endswith(("'s", "’s"))]
        stop = {"the", "a", "an", "of", "in", "and", "expansion"}
        words = [word for word in words if word.lower() not in stop]
        if len(words) >= 2:
            return " ".join(words[:3])
    return thumbnail_text(title)




def prepare_thumbnail_structure(image):
    """Preserve the source center and smoothly extend its lighting to the frame edges."""
    inset = embedded_portrait(image)
    if inset is not None:
        return ImageOps.fit(inset.convert("RGB"), (576, 1024), method=Image.Resampling.LANCZOS)
    clean = trim_letterbox(image).convert("RGB")
    center = ImageOps.fit(clean, (576, 576), method=Image.Resampling.LANCZOS)
    if is_logo_card(image):
        import numpy as np
        rgb = np.asarray(center, dtype=np.float32)
        canvas = np.zeros((1024, 576, 3), dtype=np.float32)
        canvas[224:800] = rgb
        # Progressively smooth each boundary profile as it extends outward.
        # No source strip is stretched vertically across the frame.
        for upper, length in ((True, 224), (False, 224)):
            edge = rgb[0 if upper else -1]
            profiles = []
            for sigma in (2, 8, 20, 40, 70):
                radius = int(sigma * 3)
                xx = np.arange(-radius, radius + 1, dtype=np.float32)
                kernel = np.exp(-0.5 * (xx / sigma) ** 2)
                kernel /= kernel.sum()
                padded = np.pad(edge, ((radius, radius), (0, 0)), mode="edge")
                profiles.append(np.stack([np.convolve(padded[:, c], kernel, mode="valid")
                                          for c in range(3)], axis=1))
            x_axis = np.arange(576, dtype=np.float32)
            light_x = int(np.argmax(profiles[-1].mean(axis=1)))
            for d in range(length):
                t = (d + 1) / length
                position = min(3.999, t * 4)
                lo = int(position)
                mix = position - lo
                profile = profiles[lo] * (1-mix) + profiles[lo+1] * mix
                seam = np.exp(-(d + 1) / 12.0)
                profile = edge * seam + profile * (1-seam)
                profile *= 1 + (0.07 if upper else -0.06) * t
                if upper:
                    # One broad diffuse beam reaches the top edge without vertical bands.
                    beam = np.exp(-0.5 * ((x_axis - (light_x - 24*t)) / (85 + 65*(1-t))) ** 2)
                    profile += (10 * np.sin(t * np.pi / 2) * beam)[:, None]
                row = 223-d if upper else 800+d
                canvas[row] = profile
        return Image.fromarray(np.clip(canvas, 0, 255).astype("uint8"), "RGB")
    # Full-bleed crop preserves the original scene's geometry and detail.
    return ImageOps.fit(clean, (576, 1024), method=Image.Resampling.LANCZOS,
                        centering=(0.5, 0.48))


def generate_background(title, original, scene=0, thumbnail_label=None, category=None, anchor=None,
                        reference_prepared=False, reference_info=None, seed=None, feedback=None, fresh=False, panel=None,
                        reference_strength=None, square=False, universal_profile=None, universal_shot=None):
    import torch
    from diffusers import StableDiffusionPipeline, StableDiffusionImg2ImgPipeline
    from .assets import SD_MODEL
    if panel and (not fresh or panel not in ("top", "bottom")):
        raise ValueError("Panels require fresh generation and a top or bottom name")
    if fresh and original is not None:
        raise ValueError("Fresh thumbnails cannot use an image reference")
    torch.set_num_threads(2)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    model = os.environ.get("SD_MODEL", SD_MODEL)
    creative = os.environ.get("SHORTS_CREATIVE_STORY") == "1"
    if thumbnail_label and creative:
        subject = re.sub(r'["“][^"”]*["”]', "", str(title)).strip(" ,.")
        prompt = get_prompt("THUMBNAIL_IMAGE", subject=subject)
    elif thumbnail_label:
        subject = " ".join(str(title).split()[:34]).strip(" ,.")
        style = RENDER_STYLE.get(str(category), "cinematic photography")
        palette = anchor or ATMOSPHERE.get(str(category), "natural colors")
        texture = material_cues(subject, category)
        geometry = object_render_cues(subject)
        source_palette = thumbnail_palette(original)
        palette = ", ".join(part for part in (source_palette, palette) if part)
        # Preserve the source composition through img2img and reinforce its depth in the prompt.
        if thumbnail_label and is_logo_card(original):
            prompt = ("original graphic logo, faithful original lettering and silhouette, "
                      "raised embossed letters, beveled edges, subtle metallic depth, "
                      "soft light entering from the top edge, continuous smooth light gradient, "
                      "subtle dimensional shadow on lettering only, clean background")
        else:
            subject = re.sub(r'["“][^"”]*["”]', "", subject)
            subject = re.sub(r"\b(?:text|graphic|lettering|words)\s+(?:reading|saying|with the words).*?(?:[.!?]|$)", "", subject, flags=re.I)
            prompt = (f"{subject}, preserve source silhouette and composition, "
                  "photographic scene, preserve faces and actions, "
                  "dimensional surfaces, coherent perspective, realistic depth, "
                  "directional light and contact shadows, "
                  f"{palette}, {style}, no text")
        prompt = re.sub(r",\s*,", ",", prompt)
    else:
        prompt = str(title)
    if thumbnail_label and feedback:
        prompt = refine_thumbnail_prompt(prompt, feedback)
    options = {"torch_dtype": dtype, "use_safetensors": True}
    seed = 42 + int(scene) if seed is None else int(seed)
    generator = torch.Generator(device=device).manual_seed(seed)
    # The thumbnail now uses the source image as structural conditioning.
    use_image_reference = original is not None
    from .progress import timed
    key = (model, device, use_image_reference)
    with timed("sd_load"):
        if key not in PIPELINES:
            if use_image_reference:
                PIPELINES[key] = StableDiffusionImg2ImgPipeline.from_pretrained(model, **options).to(device)
            else:
                PIPELINES[key] = StableDiffusionPipeline.from_pretrained(
                    model, requires_safety_checker=False, **options).to(device)
            PIPELINES[key].set_progress_bar_config(disable=True)
    pipeline = PIPELINES[key]
    if universal_shot and "visual" in universal_shot:
        from .four_shots import image_prompt
        prompt = image_prompt(universal_shot, pipeline.tokenizer)
    elif universal_profile and universal_shot:
        from .universal import build_universal_sd_prompt
        prompt = build_universal_sd_prompt(universal_profile, universal_shot.get("action", ""),
                                            "centered cinematic close view", universal_shot.get("focus", "subject"),
                                            pipeline.tokenizer, shot_subject=universal_shot.get("subject", ""),
                                            shot_background=universal_shot.get("background", ""))
    requested_prompt = prompt
    prompt = (prompt if universal_profile and universal_shot else
              fit_thumbnail_prompt(pipeline.tokenizer, requested_prompt) if fresh else
              fit_thumbnail_prompt(pipeline.tokenizer, requested_prompt, allow_text=is_logo_card(original)) if thumbnail_label else
              fit_clip_prompt(pipeline.tokenizer, requested_prompt, preserve_layers=bool(scene)))
    if thumbnail_label:
        global LAST_THUMBNAIL_PROMPT
        LAST_THUMBNAIL_PROMPT = prompt
    token_count = len(pipeline.tokenizer(prompt, add_special_tokens=True,
                                        truncation=False, verbose=False)["input_ids"])
    reference, has_text = None, False
    if use_image_reference:
        if thumbnail_label:
            reference = (prepare_thumbnail_structure(original) if is_logo_card(original)
                         else photo_reference(original))
        elif reference_prepared:
            reference = original
        else:
            reference, has_text = prepare_reference(original, thumbnail=not scene)
    strength = (0.60 if thumbnail_label else 0.65 if scene else 0.88) if reference is not None else None
    if reference is not None and reference_strength is not None:
        strength = max(0.05, min(float(reference_strength), 1.0))
    portrait = fresh and not panel and not square
    width, height = (576, 1024) if not (panel or square) else (512 if fresh and square else 576, 512)
    steps = 2 if fresh else 2 if creative and reference is None else 4 if thumbnail_label and reference is not None else 5 if reference is not None else 1
    if portrait:
        width = int(os.environ.get("SD_THUMBNAIL_WIDTH", "720"))
        height = int(os.environ.get("SD_THUMBNAIL_HEIGHT", "1280"))
        steps = int(os.environ.get("SD_THUMBNAIL_STEPS", "6"))
        pipeline.enable_vae_tiling()
    guidance = 0.0
    from .prompts import PANEL_NEGATIVE
    negative = PANEL_NEGATIVE if panel else None
    stage = f"thumbnail_{panel}" if panel else f"scene_{scene}" if scene else "thumbnail"
    requested_token_count = len(pipeline.tokenizer(requested_prompt, add_special_tokens=True,
                                                    truncation=False, verbose=False)["input_ids"])
    retained = all(part.strip().casefold() in prompt.casefold()
                   for part in requested_prompt.split(",") if part.strip())
    grid = dict(width=width, height=height)
    if portrait and universal_profile and reference is None and model == SD_MODEL:
        from .images import portrait_options
        grid = portrait_options(pipeline, width, height, steps, generator)
    audit("sd_request", stage=stage, model=model, requested_prompt=requested_prompt,
          effective_prompt=prompt, token_count=token_count,
          token_limit=min(77, pipeline.tokenizer.model_max_length),
          requested_token_count=requested_token_count, truncated=not retained,
          prompt_modified=prompt != requested_prompt, reference_used=reference is not None,
          reference_has_text=has_text, strength=strength, steps=steps,
          guidance_scale=guidance, negative_prompt=negative, seed=seed, reference_info=reference_info,
          width=width, height=height, initial_width=grid["width"], initial_height=grid["height"],
          source_structure_used=bool(thumbnail_label and reference is not None))
    log(f"IMAGE INPUT | {stage} | {token_count} tokens | native={width}x{height} | steps={steps}")
    with timed("sd_infer"):
        if reference is not None:
            result = pipeline(prompt=prompt, image=reference, strength=strength,
                              num_inference_steps=steps, guidance_scale=guidance,
                              negative_prompt=negative, generator=generator).images[0]
        else:
            result = pipeline(prompt=prompt, num_inference_steps=steps, guidance_scale=guidance,
                              negative_prompt=negative, generator=generator, **grid).images[0]
    if portrait:
        from .images import finish_portrait, memory_snapshot
        usage = memory_snapshot()
        audit("image_memory", stage=stage, **usage)
        log(f"MEMORY | {stage} | peak RSS={usage['peak_rss_mib']} MiB | available={usage['available_ram_mib']} MiB")
        if result.size != (width, height):
            raise RuntimeError(f"Unexpected thumbnail native resolution: {result.size}")
        if not scene:
            Path("output").mkdir(exist_ok=True)
            result.save(Path("output") / "thumbnail_native.png", compress_level=2)
        with result:
            return finish_portrait(result, SIZE)
    if square and not panel:
        return result.convert("RGB")
    if panel:
        result = ImageOps.fit(result, (SIZE[0], SIZE[1] // 2), method=Image.Resampling.LANCZOS)
    else:
        result = ImageOps.fit(trim_letterbox(result), SIZE, method=Image.Resampling.LANCZOS)
    if reference is not None and scene:
        source_frame = ImageOps.fit(reference.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
        result = Image.blend(source_frame, result.convert("RGB"), 0.40 if scene else 0.45)
    return result


def engraved_nameplate(image, label, placement="lower"):
    """Project beveled text onto a locally estimated surface direction."""
    import numpy as np
    canvas = image.convert("RGBA")
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    gy, gx = np.gradient(gray)
    text = " ".join(str(label).upper().split()) or "UNTITLED"
    probe = ImageDraw.Draw(canvas)
    for size in range(72 if placement == "top" else 96, 35, -2):
        face = font(size)
        lines = wrap(probe, text, face, int(SIZE[0] * 0.74))
        if len(lines) <= (1 if placement == "top" else 2) and all(probe.textlength(line, font=face) <= SIZE[0] * 0.74 for line in lines):
            break
    width, height = int(SIZE[0] * 0.80), max(120, round(size * 1.18 * len(lines) + 28))
    half_h = height // 2

    def region_cost(ratio):
        cy = round(SIZE[1] * ratio)
        sl = np.s_[max(0, cy-half_h):min(SIZE[1], cy+half_h), 110:970]
        # Prefer a gently textured region with fewer strong edges.
        energy = float(np.mean(np.hypot(gx[sl], gy[sl])))
        return energy + abs(ratio - 0.70) * 3

    ratio = (min((0.10, 0.15, 0.19, 0.65, 0.72, 0.80), key=region_cost) if placement == "auto" else
             min((0.10, 0.15, 0.19), key=region_cost) if placement == "top" else
             min((0.62, 0.68, 0.74, 0.80), key=region_cost))
    cy = round(SIZE[1] * ratio)
    sl = np.s_[max(0, cy-half_h):min(SIZE[1], cy+half_h), 110:970]
    slope = float(-np.sum(gx[sl] * gy[sl]) / (np.sum(gy[sl] ** 2) + 1e-6))
    slope = max(-0.06, min(0.06, slope))
    tile = Image.new("RGBA", (width, height))
    draw = ImageDraw.Draw(tile)
    line_height = round(size * 1.12)
    top = (height - line_height * len(lines)) // 2
    for i, line in enumerate(lines):
        x, y = width // 2, top + i * line_height
        if placement == "top":
            for depth in range(8, 0, -1):
                shade = (25 + depth*2, 72 + depth*2, 77 + depth*2, 245)
                draw.text((x + depth//2, y + depth), line, font=face, anchor="mt",
                          fill=shade, stroke_width=1, stroke_fill=shade)
        else:
            draw.text((x + 3, y + 5), line, font=face, anchor="mt",
                      fill=(24, 25, 22, 225), stroke_width=3, stroke_fill=(24, 25, 22, 225))
        highlight = "#ffffff" if placement == "top" else "#f3dca4"
        face_color = "#e8f7f4" if placement == "top" else "#c9ad72"
        edge_color = "#33777b" if placement == "top" else "#77633e"
        draw.text((x, y - 2), line, font=face, anchor="mt", fill=highlight)
        draw.text((x, y), line, font=face, anchor="mt", fill=face_color,
                  stroke_width=1, stroke_fill=edge_color)

    left = (SIZE[0] - width) / 2
    top_y = cy - height / 2
    tilt = slope * width
    quad = [(left, top_y-tilt/2), (left+width, top_y+tilt/2),
            (left+width-4, top_y+height+tilt/2), (left+4, top_y+height-tilt/2)]
    src = [(0, 0), (width-1, 0), (width-1, height-1), (0, height-1)]
    rows, values = [], []
    for (dx, dy), (sx, sy) in zip(quad, src):
        rows.extend(([dx, dy, 1, 0, 0, 0, -sx*dx, -sx*dy],
                     [0, 0, 0, dx, dy, 1, -sy*dx, -sy*dy]))
        values.extend((sx, sy))
    coeff = np.linalg.solve(np.asarray(rows), np.asarray(values)).tolist()
    lettering = tile.transform(SIZE, Image.Transform.PERSPECTIVE, coeff, Image.Resampling.BICUBIC)
    canvas = Image.alpha_composite(canvas, lettering)
    audit("thumbnail_lettering", label=text, y_ratio=ratio, quadrilateral=quad,
          method="surface-aligned beveled lettering")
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
    """Show the entire spoken segment on its corresponding scene preview."""
    canvas = frame.convert("RGBA")
    overlay = Image.new("RGBA", SIZE)
    draw = ImageDraw.Draw(overlay)
    hook = short_thumbnail_hook(str(hook), thumbnail_text(hook))
    hook_size = 56
    face = font(hook_size)
    while draw.textlength(hook, font=face) > 900 and hook_size > 20:
        hook_size -= 2
        face = font(hook_size)
    width = draw.textlength(hook, font=face)
    y = round(SIZE[1] * 0.16)
    draw.rounded_rectangle((540-width/2-22, y-hook_size*.68, 540+width/2+22, y+hook_size*.68),
                           radius=12, fill="#FFD60A")
    draw.text((540, y), hook, font=face, anchor="mm", fill="#111111")
    text = " ".join(str(narration or "").split())
    if text:
        size = 54
        while True:
            face = font(size)
            lines = wrap(draw, text, face, 880)
            line_height = round(size * 1.20)
            if len(lines) * line_height <= 390 or size <= 30:
                break
            size -= 2
        height = len(lines) * line_height + 44
        bottom = round(SIZE[1] * .69)
        top = bottom - height
        draw.rounded_rectangle((76, top, 1004, bottom), radius=22, fill=(0, 0, 0, 180))
        for i, line in enumerate(lines):
            draw.text((540, top + 22 + i*line_height), line, font=face, anchor="mt",
                      fill="#FFFFFF", stroke_width=2, stroke_fill="#161616")
    return Image.alpha_composite(canvas, overlay).convert("RGB")

def photo_reference(image):
    """Remove the embedded video's top caption band before adding our own overlays."""
    if image is None:
        return None
    inset = embedded_portrait(image)
    if inset is None:
        return prepare_thumbnail_structure(image)
    # The source frame frequently contains a burned-in heading near its top.
    # Crop the band and restore the vertical canvas without stretching people.
    inset = inset.crop((0, round(inset.height * .13), inset.width, inset.height))
    return ImageOps.fit(inset.convert("RGB"), (576, 1024), method=Image.Resampling.LANCZOS)


def build_chained_reference(base_capture, original_thumb, prev_frame, is_after):
    """Keep each source capture dominant; use a closer crop for its paired shot."""
    base = photo_reference(base_capture or original_thumb)
    if base is None:
        return None, {"mode": "text_only"}
    if is_after:
        w, h = base.size
        margin_x, margin_y = round(w * .055), round(h * .055)
        base = base.crop((margin_x, margin_y, w - margin_x, h - margin_y)).resize(
            (w, h), Image.Resampling.LANCZOS)
    return base, {"mode": "source_capture", "base_capture": base_capture is not None,
                  "close_crop": bool(is_after), "previous_blend": 0.0}

def scene_sequence(original, captures, source, plan):
    directory = OUT / "scene_images"
    directory.mkdir(exist_ok=True)
    from .styles import word_font_size, style
    captions = OUT / "captioned_scenes"
    captions.mkdir(exist_ok=True)
    size = word_font_size(plan.get("narration", ""), font(100))
    hook = plan.get("top_hook") or thumbnail_text(source.get("title", "")).upper()
    color = style(source.get("category_id", 24))["color"]
    log(f"CAPTIONS | full scene text | persistent hook={hook}")
    by_index = {c["index"]: c["image"] for c in captures}
    frames = []
    previous_frame = None
    for scene in plan["scenes"]:
        number = scene["number"]
        index = scene["reference_capture"]
        reference = by_index.get(index, original)
        actual_index = index if index in by_index else None
        try:
            capture = reference if actual_index is not None else None
            creative = os.environ.get("SHORTS_CREATIVE_STORY") == "1"
            if creative:
                chained, reference_info = None, {"mode": "original_fiction"}
            else:
                chained, reference_info = build_chained_reference(
                    capture, original, previous_frame, scene.get("position") == "after")
            frame = generate_background(scene["prompt"], chained, scene=number,
                                        reference_prepared=True, reference_info=reference_info,
                                        seed=42 if creative else None)
            previous_frame = frame
            label = f"{number} / AI / REF {actual_index if actual_index is not None else 'ORIGINAL'}"
        except Exception as exc:
            previous_frame = None
            log(f"WARN | scene {number} | {type(exc).__name__}; using reference")
            if os.environ.get("SHORTS_CREATIVE_STORY") == "1":
                fallback = OUT / "new_thumbnail.png"
                if not fallback.exists():
                    continue
                with Image.open(fallback) as image:
                    frame = ImageOps.fit(image.convert("RGB"), SIZE, method=Image.Resampling.LANCZOS)
                label = f"{number} / THUMBNAIL FALLBACK"
            else:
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
    log("REFERENCE | cropped portrait inset" if embedded_portrait(original) is not None else "REFERENCE | thumbnail uses original structure")
    (OUT / "thumbnail_sources.json").write_text(json.dumps(
        {"original_url": original_url, "thumbnail_reference": "original_structure"}, indent=2), encoding="utf-8")
    creative = os.environ.get("SHORTS_CREATIVE_STORY") == "1"
    logo_card = not creative and is_logo_card(original)
    label = (additional_thumbnail_phrase(titles["new_title"]) if logo_card else
             thumbnail_text(titles["new_title"])).upper()
    if logo_card and re.search(r"\bexpansion\b", titles["original_title"], re.I):
        name = re.split(r"\s+[-–—]\s+", titles["original_title"], maxsplit=1)[0]
        name = name.split(":", 1)[1].strip() if ":" in name else ""
        label = f"{name} EXPANSION".strip().upper()
    label = short_thumbnail_hook(plan.get("thumbnail_lettering"), label)
    category = source.get("category_id")
    visual = plan["visual_prompt"]
    anchor = shared_atmosphere(category, plan.get("source_brief", visual))
    seed = 42
    log("THUMBNAIL | generating one image")
    background = generate_background(visual, None if creative else original, thumbnail_label=label,
                                     category=category, anchor=anchor, seed=seed,
                                     feedback=plan.get("visual_feedback"))
    audit("thumbnail_generated", seed=seed, candidates=1)
    if logo_card:
        background = restore_logo_relief(background, original)
    generated = engraved_nameplate(background, label, placement="top")
    generated.save(OUT / "new_thumbnail.png")
    FEEDBACK_PATH.unlink(missing_ok=True)
    if os.environ.get("SHORTS_SKIP_FEEDBACK") != "1":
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
