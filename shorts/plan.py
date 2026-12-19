"""Generate title, narration, and scene plan in three minimal LLM requests."""
import json
import os
import re
from urllib.request import Request, urlopen

from .progress import log


TITLE = """Rewrite the supplied title as a specific, compelling English Shorts title.
Preserve the subject and do not invent events or claims.
Return only the title on one line, with no quotes or labels."""

NARRATION = """Write an original English Shorts voiceover using only the supplied title.
Aim for 60–75 words with a hook, progression and payoff. Avoid unsupported claims
or descriptions of unseen footage. Return only spoken narration as plain text."""

PLAN = """Create a visual plan from the supplied title and narration.
Return only a JSON object with top_hook, visual_bible, scenes, speaker_label,
and highlight_words. top_hook is a short English phrase. visual_bible describes
consistent fictional setting and cast. scenes contains six chronological objects,
each with a concrete photographic prompt. speaker_label is an uppercase English
role. highlight_words contains key nouns copied from the narration for captions.
Avoid invented factual allegations and lettering in images."""


def generate(system, data, max_tokens):
    base = os.environ.get("LLM_URL", "http://127.0.0.1:8080").rstrip("/")
    payload = {
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": json.dumps(data, ensure_ascii=False)}],
        "chat_template_kwargs": {"enable_thinking": False}, "temperature": 0.7,
        "top_p": 0.95, "top_k": 40, "min_p": 0.05, "presence_penalty": 0.0,
        "repeat_penalty": 1.0, "max_tokens": max_tokens, "stream": False}
    request = Request(base + "/v1/chat/completions", data=json.dumps(payload).encode(),
                      headers={"Content-Type": "application/json"})
    with urlopen(request, timeout=1800) as response:
        choice = json.load(response)["choices"][0]
    if choice.get("finish_reason") == "length":
        log(f"WARNING | LLM output reached {max_tokens} tokens")
    content = choice.get("message", {}).get("content") or ""
    return content.strip() if isinstance(content, str) else ""


def fallback_narration(metadata):
    title = " ".join(str(metadata.get("title") or "Everyday Discovery").split()[:14])
    return (f"Explore the idea behind {title}. Start with the details and consider what makes "
            "the subject interesting. Look at the context, then focus on the part that stands out. "
            "A closer look can reveal questions worth asking and perspectives worth comparing. "
            "What would you examine next? Keep the subject in mind and decide which detail "
            "you want to explore further.")


def fallback_plan(metadata, narration):
    title = " ".join(str(metadata.get("title") or "Everyday Discovery").split()[:12])
    views = ("wide establishing view", "close-up of a relevant detail",
             "side view of the subject", "overhead view of related objects",
             "medium view showing the setting", "closing wide view")
    return {
        "title": title, "top_hook": "A Closer Look",
        "visual_bible": "Consistent fictional photographic setting, natural lighting",
        "scenes": [{"prompt": f"{view} about {title}"} for view in views],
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
        if isinstance(value, str) and value.strip():
            plan[key] = value.strip()
    scenes = obj.get("scenes")
    if not isinstance(scenes, list):
        scenes = []
    if len(scenes) != 6:
        log(f"WARNING | received {len(scenes)} scenes; filling the six-scene layout")
    for i, scene in enumerate(scenes[:6]):
        if isinstance(scene, dict):
            value = scene.get("prompt")
            if isinstance(value, str) and value.strip():
                plan["scenes"][i]["prompt"] = value.strip()
    words = obj.get("highlight_words")
    if isinstance(words, list):
        spoken = {re.sub(r"\W+", "", word.casefold()) for word in narration.split()}
        plan["highlight_words"] = [w for w in words if isinstance(w, str)
                                   and re.sub(r"\W+", "", w.casefold()) in spoken]
    plan["top_hook"] = " ".join(plan["top_hook"].split()[:5])
    return plan


def make_plan(metadata):
    source_title = str(metadata.get("title") or "Everyday Discovery").strip()
    title = source_title
    narration = ""
    offline = os.environ.get("SHORTS_OFFLINE") == "1"
    if not offline:
        try:
            log("LLM | title | request 1/1")
            raw = generate(os.environ.get("SHORTS_TITLE_PROMPT") or TITLE, {"title": source_title}, 128)
            candidate = next((line.strip().strip('"') for line in raw.splitlines() if line.strip()), "")
            if candidate:
                title = candidate
        except Exception as exc:
            log(f"WARNING | title request failed | {type(exc).__name__}")
    if not offline:
        try:
            log("LLM | narration | request 1/1")
            narration = generate(os.environ.get("SHORTS_NARRATION_PROMPT") or NARRATION,
                                 {"title": title}, 1024)
        except Exception as exc:
            log(f"WARNING | narration request failed | {type(exc).__name__}")
    if not narration:
        log("WARNING | using input-based narration")
        narration = fallback_narration({"title": title})
    if not 60 <= len(narration.split()) <= 75:
        log("WARNING | narration outside target word count; continuing")
    obj = {}
    if not offline:
        try:
            log("LLM | visual plan | request 1/1")
            raw = generate(os.environ.get("SHORTS_PLAN_PROMPT") or PLAN,
                           {"title": title, "narration": narration}, 2200)
            obj = read_object(raw)
        except Exception as exc:
            log(f"WARNING | visual plan request failed | {type(exc).__name__}")
    if not obj:
        log("WARNING | using input-based visual plan")
    plan = normalize_plan(obj, {"title": title}, narration)
    plan["title"] = title
    return narration, plan
