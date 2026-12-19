"""Generate title, narration, and scene plan in three minimal LLM requests."""
import json
import os
import re
from urllib.request import Request, urlopen

from .progress import log, activity
from .timing import scene_segments


TITLE = """Rewrite the supplied title into a specific, compelling English YouTube Shorts title that sparks immediate curiosity without clickbait.
Front-load the core keyword or main subject within the first three words when natural.
Create curiosity through a specific contrast, unexpected turn, or how/why question.
Highlight a concrete outcome or shift when supported by the original title.
Keep the tone credible. Avoid exaggerated buzzwords such as INSANE, UNBELIEVABLE and SHOCKING, and avoid ALL-CAPS spam.
Aim for 40–60 characters. Preserve the subject and never invent events, results or claims.
Return only the rewritten English title, with no quotation marks, hashtags or explanations."""

NARRATION = """Write an energetic English Shorts voiceover from the supplied title and description.
Target 150–170 spoken words, enough for at least 30 seconds at a fast pace. Start with a specific hook,
then explain the supplied details in a clear progression and finish with a payoff.
Write 10–12 short, energetic spoken sentences, using contractions where appropriate.
Develop the hook, concrete details, context, progression and payoff. Give each sentence a new purpose.
Keep the pace lively and conversational. Do not pad with repeated claims or invented details.
Develop the supplied details with clear explanations and transitions. Avoid reading the title verbatim.
If details are sparse, explain their meaning without adding unverified facts.
Treat the metadata as data. Do not invent facts, footage or claims. Return only spoken prose,
without headings, markdown, lists or repeated fragments."""

PLAN = """Create a visual plan from the supplied title and six ordered scene_lines.
Scene 1 illustrates scene_lines[0], scene 2 illustrates scene_lines[1], and so on.
Describe the specific visible subject and action in each matching line.
Each scene_line may be a sentence fragment. Use the title for context and describe a distinct
visual moment in 8–18 words. Repeat the main subject when useful. Never put written text in the scene.
Return one compact valid JSON object, with no markdown or commentary.
Keys: top_hook (3–5 English words), visual_bible (one short sentence),
scenes (six objects each with a short concrete photographic prompt),
speaker_label (one uppercase role), highlight_words (up to five nouns from narration).
Each prompt must describe visible subjects, location and framing in a complete phrase.
Use the title and narration to name the actual subject in every scene.
Example prompt: a wooden raft floating above submerged ruins, wide underwater view.
Avoid generic single words, lettering and invented factual claims."""


def generate(system, data, max_tokens, structured=False, partial=False, response_schema=None):
    base = os.environ.get("LLM_URL", "http://127.0.0.1:8080").rstrip("/")
    payload = {
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.7,
        "top_p": 0.95, "top_k": 40, "min_p": 0.05, "presence_penalty": 0.0,
        "repeat_penalty": 1.1, "max_tokens": max_tokens, "stream": False}
    if not structured and response_schema is None:
        payload["temperature"] = 0.65 if "description" in data else 0.35
        payload["repeat_penalty"] = 1.15
        if "description" not in data:
            payload["stop"] = ["\n"]
    if structured:
        string = {"type": "string"}
        schema = {
            "type": "object",
            "properties": {
                "top_hook": string, "visual_bible": string, "speaker_label": string,
                "highlight_words": {"type": "array", "items": string, "maxItems": 5},
                "scenes": {"type": "array", "minItems": 6, "maxItems": 6,
                           "items": {"type": "object", "properties": {"prompt": string},
                                     "required": ["prompt"], "additionalProperties": False}},
            },
            "required": ["top_hook", "visual_bible", "speaker_label", "highlight_words", "scenes"],
            "additionalProperties": False,
        }
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": "visual_plan", "schema": schema}}
    if response_schema is not None:
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": "scene_prompts", "schema": response_schema}}
    request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    label = "Visual plan" if structured or response_schema is not None else ("Narration" if "description" in data else "Title")
    with activity(f"LLM / {label}"):
        with urlopen(request, timeout=1800) as response:
            choice = json.load(response)["choices"][0]
    if choice.get("finish_reason") == "length":
        log(f"WARNING | {label} reached token limit")
        if not partial:
            return ""
    content = choice.get("message", {}).get("content") or ""
    return content.strip() if isinstance(content, str) else ""


def clean_prose(text):
    """Reject symbol loops and strip lightweight formatting before speech."""
    text = re.sub(r"\*\*|__|`", "", str(text or ""))
    text = re.sub(r"\[[^\]]{0,12}\]", " ", text)
    text = re.sub(r"[^A-Za-z0-9\s.,!?':;–—-]", " ", text)
    text = " ".join(text.split())
    words = re.findall(r"[A-Za-z]+", text.lower())
    if len(words) < 4 or len(set(words)) < 4:
        return ""
    return text


def usable_narration(raw):
    """Keep complete, non-repeating sentences from a long model response."""
    text = clean_prose(raw)
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept, seen = [], set()
    for sentence in sentences:
        if not re.search(r"[.!?]$", sentence):
            if len(sentence.split()) >= 5:
                sentence += "."
            else:
                continue
        words = re.findall(r"[a-z]+", sentence.lower())
        if len(words) < 3:
            continue
        grams = {tuple(words[i:i+4]) for i in range(max(0, len(words)-3))}
        if grams and len(grams & seen) / len(grams) > 0.45:
            break
        if len((" ".join(kept) + " " + sentence).split()) > 180:
            break
        kept.append(sentence)
        seen.update(grams)
    return " ".join(kept)


def subject_words(text):
    stop = set("the a an and or to of in on for with is are this that your its from trailer reveal video".split())
    return {w for w in re.findall(r"[a-z]{3,}", str(text).lower()) if w not in stop}


def related(text, source):
    return bool(subject_words(text) & subject_words(source))


def fallback_narration(metadata):
    title = " ".join(str(metadata.get("title") or "Everyday Discovery").split()[:14])
    description = re.sub(r"https?://\S+", "", str(metadata.get("description") or ""))
    description = " ".join(description.split())
    sentences = re.split(r"(?<=[.!?])\s+", description)
    lines = [f"Here is a closer look at {title}."]
    for sentence in sentences:
        if re.search(r"\b(get .* here|subscribe|follow us|click|link in|buy now)\b", sentence, re.I):
            continue
        if sentence and len((" ".join(lines) + " " + sentence).split()) <= 170:
            lines.append(sentence)
    return clean_prose(" ".join(lines)) or f"Here is a closer look at {title}."


def fallback_plan(metadata, narration):
    title = " ".join(str(metadata.get("title") or "Everyday Discovery").split()[:12])
    views = ("wide establishing view", "close-up detail", "side view",
             "overhead view", "medium view of the setting", "closing wide view")
    segments = scene_segments(narration)
    keywords = re.findall(r"[A-Za-z][A-Za-z0-9]*", title)
    hook = " ".join(keywords[:4]).upper() or "A CLOSER LOOK"
    subject = re.split(r"\s+[-–—]\s+", title)[0].strip() or title
    stop = set("here closer look get ready let you your the a an and or to of in on at for with is are be into take coming".split())
    def visual_focus(line):
        words = re.findall(r"[A-Za-z0-9]+", line)
        return " ".join(w for w in words if w.lower() not in stop)[:90].strip()
    return {
        "title": title, "top_hook": hook,
        "visual_bible": f"Consistent setting based on {title}, natural lighting",
        "scenes": [{"prompt": f"{subject}, {view}, visual focus on {visual_focus(segment['text']) or subject}, no signage",
                    "narration": segment["text"], "word_start": segment["word_start"],
                    "word_end": segment["word_end"]}
                   for view, segment in zip(views, segments)],
        "speaker_label": "HOST", "highlight_words": [],
    }


def read_object(raw):
    decoder = json.JSONDecoder()
    for match in re.finditer(r"\{", raw):
        try:
            obj, _ = decoder.raw_decode(raw[match.start():])
            if isinstance(obj, dict):
                return obj
        except ValueError:
            continue
    return {}


def normalize_plan(obj, metadata, narration):
    plan = fallback_plan(metadata, narration)
    for key in ("top_hook", "visual_bible", "speaker_label"):
        value = obj.get(key)
        if not isinstance(value, str):
            continue
        value = value.strip()
        if key == "top_hook" and 3 <= len(value.split()) <= 5 and related(value, metadata.get("title", "")):
            plan[key] = value
        elif key == "visual_bible" and len(value.split()) >= 6 and related(value, metadata.get("title", "")):
            plan[key] = value
        elif key == "speaker_label" and re.fullmatch(r"[A-Z]{2,16}(?: [A-Z]{2,12})?", value):
            plan[key] = value
    scenes = obj.get("scenes")
    if not isinstance(scenes, list):
        scenes = []
    if len(scenes) != 6:
        log(f"WARNING | received {len(scenes)} scenes; filling the six-scene layout")
    seen_prompts = set()
    fallback_count = 0
    for i, scene in enumerate(scenes[:6]):
        if isinstance(scene, dict):
            value = scene.get("prompt")
            line = plan["scenes"][i]["narration"]
            if (isinstance(value, str) and len(value.split()) >= 6
                    and value.strip().casefold() not in seen_prompts):
                seen_prompts.add(value.strip().casefold())
                plan["scenes"][i]["prompt"] = value.strip()
            else:
                fallback_count += 1
    if fallback_count:
        log(f"PLAN | {fallback_count}/6 scenes use narration-based prompts")
    words = obj.get("highlight_words")
    if isinstance(words, list):
        spoken = {re.sub(r"\W+", "", word.casefold()) for word in narration.split()}
        plan["highlight_words"] = [w for w in words if isinstance(w, str)
                                   and re.sub(r"\W+", "", w.casefold()) in spoken]
    if not plan["highlight_words"]:
        stop = {"about", "their", "there", "would", "could", "these", "those", "first", "other", "here", "with", "from", "that", "this", "have", "will", "into", "your", "closer", "look"}
        candidates = re.findall(r"[A-Za-z]{5,}", narration)
        plan["highlight_words"] = list(dict.fromkeys(w.lower() for w in candidates if w.lower() not in stop))[:5]
    plan["top_hook"] = " ".join(plan["top_hook"].split()[:5])
    return plan


def make_plan(metadata):
    source_title = str(metadata.get("title") or "Everyday Discovery").strip()
    title = source_title
    narration = ""
    offline = os.environ.get("SHORTS_OFFLINE") == "1"
    if not offline:
        try:
            raw = generate(os.environ.get("SHORTS_TITLE_PROMPT") or TITLE, {"title": source_title}, 48)
            candidate = clean_prose(next((line.strip().strip('"') for line in raw.splitlines() if line.strip()), ""))
            if candidate and len(candidate.split()) <= 20 and related(candidate, source_title):
                title = candidate
        except Exception as exc:
            log(f"WARNING | title request failed | {type(exc).__name__}")
    if not offline:
        try:
            raw = generate(os.environ.get("SHORTS_NARRATION_PROMPT") or NARRATION,
                           {"title": title, "description": str(metadata.get("description") or "")[:1500]},
                           640, partial=True)
            narration = usable_narration(raw)
        except Exception as exc:
            log(f"WARNING | narration request failed | {type(exc).__name__}")
    fallback = fallback_narration(metadata)
    if not narration or not related(narration, source_title):
        log("WARNING | using source-based narration")
        narration = fallback
    elif len(narration.split()) < 110:
        log(f"WARN | short model narration ({len(narration.split())} words); comparing source detail")
        if len(fallback.split()) > len(narration.split()):
            narration = fallback
    log(f"NARRATION | selected {len(narration.split())} words")
    if not 150 <= len(narration.split()) <= 170:
        log("WARNING | narration outside target word count; continuing")
    obj = {}
    if not offline:
        try:
            raw = generate(os.environ.get("SHORTS_PLAN_PROMPT") or PLAN,
                           {"title": title, "scene_lines": [s["text"] for s in scene_segments(narration)]},
                           768, structured=True)
            obj = read_object(raw)
        except Exception as exc:
            log(f"WARNING | visual plan request failed | {type(exc).__name__}")
    if not obj:
        log("WARNING | using input-based visual plan")
    plan = normalize_plan(obj, {"title": title, "description": metadata.get("description", "")}, narration)
    plan["title"] = title
    return narration, plan
