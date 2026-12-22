"""Generate title, narration, and scene plan in three minimal LLM requests."""
import json
import os
import re
from urllib.request import Request, urlopen

from .progress import log, activity, audit
from .timing import scene_segments


TITLE = """Rewrite the source title as ONE natural, source-grounded English Shorts title.
Use 5-9 words and no more than 55 characters including spaces.
Place the main named subject in the first three words and preserve exact spelling,
actor-to-target relationship, numbers, dates and negation. Use only the supplied title
and description; do not add an event, motive, cause, outcome or outside fact.
Make the specific supported curiosity clear without revealing an unsupported payoff.
Avoid generic labels and hype words such as Trailer, Video, Reveal, Official,
INSANE, SHOCKING and UNBELIEVABLE. Output one plain line only, without a period,
quotes, hashtags, markdown, label or explanation. Silently check all limits before returning."""

NARRATION = """Write an energetic, natural English Shorts voiceover from the supplied source facts.
The target is a 30-second spoken video: write exactly SIX complete spoken sentences,
one sentence per shot, and 84-102 whitespace-separated words total. Aim for 90-96 words
and 15-16 words per sentence. Use this exact progression:
1: Open with the core subject and the strongest supported curiosity.
2: State the clearest primary fact with a concrete detail.
3: Add a different, non-repeated supporting fact.
4: Explain another distinct supported detail or its direct practical effect.
5: Attribute one genuine viewer reaction when available; otherwise use another source fact.
6: Resolve the opening question with the strongest remaining supported takeaway.
Preserve names, actor-target relationships, numbers and negation exactly. Never invent
dialogue, motives, causes, dates, outcomes or audience consensus. Do not copy the source
title as narration. Use simple, pronounceable words and natural contractions for clear
speech at approximately 180-195 words per minute. Avoid URLs, handles, abbreviations,
symbol-heavy text, fragments, filler and repeated claims. Count each sentence and the
total silently; revise until every sentence is 14-17 words and the total is 84-102.
Output only the six spoken sentences as one paragraph, with no labels or markdown."""

SCENE_GEN_PROMPT = """Return one valid JSON object with a scenes array of exactly six objects,
each containing one non-empty prompt string. Match the six scene_lines in their original order.
Each prompt must contain 18-22 concise visual words and depict one visible action from its line.
Describe the main subject first, then physical action, relevant surface or material, foreground
and background. Keep the same subject identity, appearance, clothing, props and location consistent
across all six scenes. Scenes 1, 3 and 5 establish environment and scale; scenes 2, 4 and 6
show a distinct close detail or action. Make the subject fully visible and unobstructed.
Do not include captions, lettering, logos, watermarks, abstract emotions or unsupported claims.
Check that all six prompts are distinct, ordered, complete and within the word range before returning."""

PLAN = """Create a complete visual plan from the supplied title and six ordered scene_lines.
Return one valid JSON object with exactly these keys: top_hook, visual_bible, speaker_label,
highlight_words and scenes. Do not omit any key or return null or empty strings.
top_hook: 3-5 English words grounded in the title and source facts.
visual_bible: one concise sentence describing the consistent subject, setting and visual style.
speaker_label: one uppercase role label. highlight_words: up to five exact words from the narration.
scenes: exactly six objects, each with one non-empty prompt, in scene_lines order.
Each prompt must describe the visible subject, one physical action, relevant surface and setting.
Scenes 1, 3 and 5 show environment and scale; scenes 2, 4 and 6 show a distinct physical detail.
Keep subject identity, clothing, props, setting and lighting continuity across all scenes.
Avoid lettering, logos, invented facts, abstract descriptions and repeated prompts.
Before returning, verify all keys, six ordered scenes, non-empty prompts and source consistency.
The renderer adds framing and style. Return JSON only, with no markdown or explanation."""



def generate(system, data, max_tokens, structured=False, partial=False, response_schema=None, temperature=None, sampling=None, raw_output=False):
    base = os.environ.get("LLM_URL", "http://127.0.0.1:8080").rstrip("/")
    payload = {
        "model": "qwen3-4b-instruct-2507",
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        "temperature": 0.6,
        "top_p": 0.80, "top_k": 20, "min_p": 0.0, "presence_penalty": 0.0,
        "repeat_penalty": 1.05, "max_tokens": max_tokens, "stream": False}
    if not structured and response_schema is None:
        payload["temperature"] = 0.65 if "description" in data else 0.4
        payload["repeat_penalty"] = 1.05
        if "description" not in data and not raw_output:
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
        payload["temperature"] = 0.65
        payload["repeat_penalty"] = 1.05
        payload["response_format"] = {"type": "json_schema",
                                      "json_schema": {"name": "scene_prompts", "schema": response_schema}}
    if temperature is not None:
        payload["temperature"] = temperature
    if sampling:
        for key in ("temperature", "top_p", "top_k", "presence_penalty", "frequency_penalty", "repeat_penalty"):
            if key in sampling:
                payload[key] = sampling[key]
    request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    properties = (response_schema or {}).get("properties", {})
    if "sentences" in data and "highlights" in properties:
        label = "Caption emphasis"
    elif "subject" in properties and "scenes" in properties:
        label = "Video shots"
    elif "selected_id" in properties:
        label = "Video selection"
    elif "core_question" in properties:
        label = "Source facts and audience claims"
    elif "conclusion_hook" in properties:
        label = "Six-shot narration and camera"
    elif "point" in properties:
        label = "Audience interest"
    elif "scene_visual" in properties:
        label = "Thumbnail scene"
    elif "visual_profile" in properties and "shots" in properties:
        label = "Universal story and shots"
    elif "title" in properties and "narration" in properties:
        label = "Story creation"
    else:
        label = ("Thumbnail direction" if "thumbnail_title" in data else
                 "Visual plan" if structured or response_schema is not None else
                 "Narration" if "description" in data or "new_title" in data else "Title")
    from uuid import uuid4
    audit_id = uuid4().hex
    audit("llm_request", id=audit_id, stage=label, payload=payload)
    import time
    started = time.monotonic()
    try:
        with activity(f"LLM / {label}"):
            with urlopen(request, timeout=1800) as response:
                completion = json.load(response)
                choice = completion["choices"][0]
    except Exception as exc:
        audit("llm_error", id=audit_id, stage=label, error=type(exc).__name__)
        raise
    audit("timing", name=f"qwen_{label}", seconds=round(time.monotonic() - started, 3))
    audit("llm_response", id=audit_id, stage=label, choice=choice, usage=completion.get("usage"))
    if choice.get("finish_reason") == "length":
        log(f"WARNING | {label} reached token limit")
        if not partial:
            return ""
    content = choice.get("message", {}).get("content") or ""
    return content.strip() if isinstance(content, str) else ""


def clean_prose(text):
    """Remove emoji while preserving punctuation and English contractions."""
    text = str(text or "").translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"'}))
    text = re.sub(r"[\U0001F000-\U0001FAFF\u2600-\u27BF\uFE0E\uFE0F\u200D\u20E3]", "", text)
    text = re.sub(r"\*\*|__|\x60", "", text)
    text = re.sub(r"\[[^\]]{0,12}\]", " ", text)
    text = re.sub(r"\b(that|it|he|she|there|what|who|here|where|how|let|we|you|they|I)\s+(s|re|ve|ll|d)\b",
                  r"\1'\2", text, flags=re.I)
    text = re.sub(r"[^\w\s$€£.,!?':;–—-]", " ", text, flags=re.UNICODE)
    text = re.sub(r"\b(?:with|and|or)\s+(?:and|or)\s*(?=[,.!?]|$)", "", text, flags=re.I)
    text = re.sub(r"\s+([,.!?;:])", r"\1", text)
    text = re.sub(r",\s*,+", ",", text)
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


def clean_source_description(description):
    """Remove markup, links, hashtags, and clear promotional sentences before title generation."""
    text = re.sub(r"<[^>]*>", " ", str(description or ""))
    text = re.sub(r"https?://\S+|www\.\S+", " ", text, flags=re.I)
    text = re.sub(r"(?<!\w)#[\w]+", " ", text, flags=re.UNICODE)
    promotional = re.compile(
        r"\b(?:creator\s*code|use\s+code|discount\s*code|promo\s*code|"
        r"subscribe(?:\s+now)?|follow\s+(?:me|us)|click\s+the\s+link|"
        r"buy\s+now|join\s+(?:my|our)\s+discord|watch\s+more|"
        r"sponsored\s+by|paid\s+promotion|link\s+in\s+description)\b",
        re.I,
    )
    sentences = re.split(r"(?<=[.!?])\s+|[\r\n]+", text)
    kept = [sentence.strip() for sentence in sentences
            if sentence.strip() and not promotional.search(sentence)]
    text = re.sub(r"\s+", " ", " ".join(kept)).strip()
    return text[:300]


def short_source_title(source):
    """Keep a compact, recognizable source-title fallback within Shorts title limits."""
    text = re.sub(r"\s+", " ", str(source or "Everyday Discovery")).strip()
    text = re.split(r"(?<=[.!?])\s+", text, maxsplit=1)[0].strip(" .!?")
    kept = []
    for word in text.split()[:9]:
        candidate = " ".join((*kept, word))
        if len(candidate) > 55:
            break
        kept.append(word)
    return " ".join(kept).rstrip(" ,;:-.!?") or "Everyday Discovery"


_BANNER_LABEL = re.compile(
    r"\b(?:main answer|key detail|core topic|topic line|answer line|line (?:one|two|1|2)|"
    r"top hook|placeholder|insert here|unknown|uncertain(?:ty)?|possibly|maybe|perhaps)\b", re.I)


def source_banner(first, second, conclusion, *, source_title="", headline="", facts=()):
    """Collapse invalid headline slots into actual source phrases, never schema labels."""
    def words(value):
        if _BANNER_LABEL.search(str(value)):
            return []
        return re.findall(r"[A-Z0-9]+(?:[-'’][A-Z0-9]+)*", str(value or "").upper())
    lead = words(source_title)
    answer = words(conclusion)
    facts = [words(x) for x in facts]
    evidence = set(lead + answer + [w for row in facts for w in row])
    a, b = words(first), words(second)

    def supported(row):
        extra = set(row) - evidence - {"A", "AN", "THE", "ON", "THIS", "IN", "IS", "TO"}
        if not extra:
            return True
        # A validated headline can contribute a descriptive word, never a new date.
        return (len(extra) == 1 and bool(set(row) & evidence) and extra <= set(words(headline))
                and not re.search(r"\d|JAN|FEB|MAR|APR|MAY|JUN|JUL|AUG|SEP|OCT|NOV|DEC|"
                                  r"TODAY|TONIGHT|TOMORROW|EARLY|LATE|CONFIRM|CANCEL", next(iter(extra))))

    def trim(row):
        while row and row[0] in {"THE", "A", "AN", "IN", "ON", "AT", "AND", "OR", "TO", "FOR"}:
            row = row[1:]
        return row

    topic = trim(lead) or trim(answer) or next((trim(x) for x in facts if trim(x)), [])
    # Keep a connected name intact, even if it follows a platform or publisher.
    name = re.search(r"\b([A-Z][\w'-]+ (?:on|of|and|in|for|at) [A-Z][\w'-]+)\b", conclusion or "")
    connected = words(name[1]) if name else []
    if connected and (not a or a[-1] == connected[0] or a == connected):
        a = connected
        after = conclusion[name.end():].strip()
        action = re.match(r"([A-Za-z]+s) are (?:officially )?returning\b", after, re.I)
        if action and not set(answer) & {"NOT", "NEVER", "NO", "WITHOUT"}:
            return " ".join(a), action[1].upper() + " RETURN"
    if len(a) not in (2, 3) or a == b or not supported(a):
        a = topic[:2]
    if not a:
        a = trim(answer)[:2]
    tail = trim(answer)
    if a and tail[:len(a)] == a:
        tail = trim(tail[len(a):])
    tail = [word for word in tail if word not in {"EVENT", "ON", "THE", "A", "AN", "IS"}]
    # Preserve negation. Never slice 'NOT CONFIRMED' into a positive claim.
    choices = [b, tail, *[trim(row) for row in facts], trim(lead[len(a):])]
    for row in choices:
        if not 2 <= len(row) <= 3 or not supported(row) or not set(row)-set(a):
            continue
        if row[-1] in {"THE", "A", "OF", "IS", "OR", "AND", "ON", "TO", "NOT"}:
            continue
        if ("NOT" in answer or "NO" in answer) and "CONFIRMED" in row and "NOT" not in row:
            continue
        return " ".join(a), " ".join(row)
    # With sparse material a single grounded line is preferable to a filler badge.
    if len(tail) > 3 and not set(tail) & {"NOT", "NEVER", "NO", "WITHOUT"}:
        if set(tail[-2:])-set(a):
            return " ".join(a), " ".join(tail[-2:])
    return " ".join(a), ""


def valid_short_title(candidate, source):
    """Require concise output and preserve the source's leading subject and word order."""
    value = " ".join(str(candidate or "").split()).strip('"“”')
    value = re.sub(r"\s+([.!?])", r"\1", value).rstrip(" .!?")
    words = value.split()
    if not value or len(value) > 55 or not 5 <= len(words) <= 9:
        return False
    if re.search(r"[.!?](?=\s+\S)", value):
        return False

    stop = set("the a an and or to of in on for with is are was were be by how why what when where who this that these those".split())
    source_lead = re.findall(r"[A-Za-z0-9]+", str(source or ""))[:4]
    lead_terms = [word.lower() for word in source_lead if word.lower() not in stop]
    if not lead_terms:
        return False

    candidate_terms = [word.lower() for word in re.findall(r"[A-Za-z0-9]+", value)]
    if ({"today", "tomorrow", "tonight", "yesterday"} & set(candidate_terms)) - set(str(source).casefold().split()):
        return False
    if lead_terms[0] not in candidate_terms[:4]:
        return False

    # A retained source term from after the leading subject cannot precede it.
    anchor_position = candidate_terms.index(lead_terms[0])
    source_later_terms = subject_words(" ".join(source_lead[1:]))
    for term in source_later_terms:
        if term in candidate_terms and candidate_terms.index(term) < anchor_position:
            return False

    source_terms = subject_words(source)
    shared_terms = subject_words(value) & source_terms
    return len(shared_terms) >= min(2, len(source_terms)) and bool(source_terms)


def fallback_narration(metadata):
    title = " ".join(str(metadata.get("title") or "Everyday Discovery").split()[:14])
    description = clean_source_description(metadata.get("description"))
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
    title = short_source_title(source_title)
    narration = ""
    offline = os.environ.get("SHORTS_OFFLINE") == "1"
    if not offline:
        try:
            raw = generate(os.environ.get("SHORTS_TITLE_PROMPT") or TITLE,
                           {"title": source_title,
                            "description": clean_source_description(metadata.get("description"))},
                           48)
            candidate = clean_prose(next((line.strip().strip('"') for line in raw.splitlines() if line.strip()), ""))
            if valid_short_title(candidate, source_title):
                title = candidate.rstrip(" .!?")
            else:
                log("WARNING | generated title failed length, sentence, or source-identity checks; using compact source title")
        except Exception as exc:
            log(f"WARNING | title request failed | {type(exc).__name__}")
    if not offline:
        try:
            raw = generate(os.environ.get("SHORTS_NARRATION_PROMPT") or NARRATION,
                           {"title": title, "description": clean_source_description(metadata.get("description"))[:1500]},
                           800, partial=True)
            narration = usable_narration(raw)
        except Exception as exc:
            log(f"WARNING | narration request failed | {type(exc).__name__}")
    fallback = fallback_narration(metadata)
    if not narration or not related(narration, source_title):
        log("WARNING | using source-based narration")
        narration = fallback
    elif len(narration.split()) < 95:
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
                           900, structured=True)
            obj = read_object(raw)
        except Exception as exc:
            log(f"WARNING | visual plan request failed | {type(exc).__name__}")
    if not obj:
        log("WARNING | using input-based visual plan")
    plan = normalize_plan(obj, {"title": title, "description": metadata.get("description", "")}, narration)
    plan["title"] = title
    return narration, plan
