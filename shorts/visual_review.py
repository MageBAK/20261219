"""Analyze source visuals and plan an explanatory thumbnail review."""
import gc
import json
import os
from pathlib import Path
import re
import sys

from .progress import audit, log, quiet_output
from .prompts import get_prompt, build_input, output_schema

OUT = Path("output")
VISION_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def collect_comments(video_id):
    """Sample public top-level comments without collecting author identifiers."""
    from urllib.parse import urlencode
    from urllib.request import urlopen
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key or not re.fullmatch(r"[A-Za-z0-9_-]{11}", str(video_id or "")):
        return {"comments": [], "status": "unavailable"}
    comments, seen, errors = [], set(), []
    for order, limit in (("relevance", 100),):
        params = {"part": "snippet", "videoId": video_id, "order": order,
                  "maxResults": limit, "textFormat": "plainText", "key": key}
        try:
            with urlopen("https://www.googleapis.com/youtube/v3/commentThreads?" + urlencode(params),
                         timeout=30) as response:
                items = json.load(response).get("items", [])
            for item in items:
                thread = item.get("snippet") or {}
                top = thread.get("topLevelComment") or {}
                snippet = top.get("snippet") or {}
                identity = top.get("id") or item.get("id")
                if not identity or identity in seen:
                    continue
                seen.add(identity)
                text = str(snippet.get("textDisplay") or "").strip()
                if text:
                    comments.append({"text": text, "likes": snippet.get("likeCount", 0),
                                     "replies": thread.get("totalReplyCount", 0),
                                     "published_at": snippet.get("publishedAt"), "sample": order})
        except (OSError, ValueError, TypeError, KeyError) as exc:
            errors.append(f"{order}: {type(exc).__name__}")
            log(f"WARN | comments {order} | {type(exc).__name__}")
    log(f"COMMENTS | {len(comments)} unique public comments")
    return {"comments": comments, "status": "partial" if errors else "ok", "errors": errors}


def summarize_comments(comments):
    """Summarize a small, diverse sample; comments cannot establish events."""
    from .plan import generate, read_object
    if not comments:
        return []
    ranked = sorted(comments, key=lambda item: (item.get("likes") or 0, item.get("replies") or 0), reverse=True)
    # Preserve both relevance and recency samples, avoiding repeated emoji-only entries.
    selected, seen = [], set()
    for item in ranked:
        text = item["text"].strip()
        signature = re.sub(r"\s+", " ", text.casefold())
        if signature in seen or len(re.findall(r"[^\W\d_]", text, re.UNICODE)) < 5:
            continue
        seen.add(signature)
        selected.append({**item, "text": text[:180]})
        if len(selected) == 10:
            break
    if not selected or os.environ.get("SHORTS_OFFLINE") == "1":
        return [{"note": "Mostly short or emoji-only reactions; insufficient evidence for specific events."}]
    schema = output_schema("COMMENTS")
    try:
        raw = generate(
                get_prompt("COMMENTS"),
            build_input("COMMENTS", comment_sample=selected, sample_size=len(comments)), 650, response_schema=schema)
        summary = read_object(raw)
        return [summary] if summary else [{"note": "Comment summary unavailable."}]
    except Exception as exc:
        log(f"WARN | comment analysis | {type(exc).__name__}")
        return [{"note": "Comment summary unavailable."}]


def grounded_title(candidate, original):
    """Keep named subjects from the source and reject unsupported sensitive speculation."""
    from difflib import SequenceMatcher
    candidate = str(candidate or "").strip()
    original = str(original or "").strip()
    sensitive = (r"\b(?:baby|babies|pregnan\w*|gender reveal|medical|diagnos\w*|dead|death|died|"
                 r"arrest\w*|criminal|cheat\w*|divorc\w*)\b")
    if any(not re.search(re.escape(m.group()), original, re.I)
           for m in re.finditer(sensitive, candidate, re.I)):
        candidate = ""
    pair = re.search(r"\b([A-Z][a-z]+) and ([A-Z][a-z]+)\b", original)
    if pair:
        names = pair.groups()
        for name in names:
            candidate = re.sub(r"\b[A-Z][a-z]+\b",
                lambda m: name if SequenceMatcher(None, m.group().casefold(), name.casefold()).ratio() >= .82
                else m.group(), candidate)
        if not all(re.search(r"\b" + re.escape(name) + r"\b", candidate, re.I) for name in names):
            if re.search(r"#blooper\b", original, re.I):
                return f"{names[0]} and {names[1]} — A Couple's Blooper"
            return f"{names[0]} and {names[1]} — A Closer Look"
    if candidate:
        return candidate
    if pair and re.search(r"#blooper\b", original, re.I):
        return f"{pair.group(1)} and {pair.group(2)} — A Couple's Blooper"
    cleaned = re.sub(r"#\w+|[^\w\s.,!?'\u2019:–—$£€-]", " ", original)
    return " ".join(cleaned.split()) or "A Closer Look"

def analyze():
    from .thumbnail_review import download_source, download_captures
    OUT.mkdir(exist_ok=True)
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    comments = collect_comments(source.get("video_id"))
    write("audience_comments.json", comments)
    original, url, base = download_source(source)
    captures = download_captures(base)
    selected_capture = min(captures, key=lambda item: abs(item["index"] - 2)) if captures else None
    inputs = ([("thumbnail", original)] if original is not None else [])
    if selected_capture is not None:
        inputs.append((f"capture_{selected_capture['index']}", selected_capture["image"]))
    log(f"VISION | selected {len(inputs)} representative frame(s) from {len(captures)} capture(s)")
    observations = {}
    error = None
    if inputs:
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForVision2Seq
            torch.set_num_threads(2)
            log(f"ENGINE | loading | SmolVLM-256M-Instruct | repo={VISION_MODEL}")
            with quiet_output():
                processor = AutoProcessor.from_pretrained(VISION_MODEL)
                model = AutoModelForVision2Seq.from_pretrained(
                    VISION_MODEL, torch_dtype=torch.float32, use_safetensors=True).eval()
            for name, image in inputs:
                try:
                    image = image.copy().convert("RGB")
                    image.thumbnail((768, 768))
                    question = get_prompt("VISION")
                    messages = [{"role": "user", "content": [
                        {"type": "image"}, {"type": "text", "text": question}]}]
                    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
                    batch = processor(text=prompt, images=[image], return_tensors="pt")
                    with torch.inference_mode():
                        tokens = model.generate(**batch, max_new_tokens=96, do_sample=False)
                    answer = processor.batch_decode(tokens[:, batch["input_ids"].shape[1]:],
                                                    skip_special_tokens=True)[0].strip()
                    observations[name] = {"description": answer, "method": "vision model"}
                    audit("source_visual_observation", image=name, prompt=question, response=answer)
                    summary = " ".join(answer.split())[:180]
                    log(f"VISION | {name} | {summary}{'…' if len(answer) > 180 else ''}")
                except Exception as exc:
                    observations[name] = {"description": "", "error": type(exc).__name__}
                    log(f"WARN | vision {name} | {type(exc).__name__}")
            del model, processor
            gc.collect()
        except Exception as exc:
            error = type(exc).__name__
            log(f"WARN | vision model unavailable | {error}; using metadata only")
    write("visual_analysis.json", {"model": VISION_MODEL, "thumbnail_url": url,
          "observations": observations, "error": error,
          "note": "Captures are YouTube thumbnail candidates; exact timestamps are not known."})


def plan():
    """Create an original fictional story inspired by the source's broad appeal."""
    from .plan import generate, clean_prose, usable_narration, read_object
    from .thumbnail_review import assemble_scene_prompt, visual_brief, short_thumbnail_hook
    from .timing import scene_segments
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "visual_analysis.json").read_text(encoding="utf-8"))
    comment_data = json.loads((OUT / "audience_comments.json").read_text(encoding="utf-8")) if (OUT / "audience_comments.json").exists() else {"comments": [], "status": "unavailable"}
    reactions = summarize_comments(comment_data.get("comments", []))
    write("audience_reactions.json", {"sample_size": len(comment_data.get("comments", [])),
          "status": comment_data.get("status"), "summaries": reactions})
    evidence = {k: v["description"] for k, v in analysis.get("observations", {}).items() if v.get("description")}
    inspiration = build_input("STORY", original_title=source.get("title", ""),
                              description=visual_brief(source), visual_observations=evidence,
                              audience_reactions=reactions, category_id=source.get("category_id"))
    brief = {}
    online = os.environ.get("SHORTS_OFFLINE") != "1"
    if online:
        try:
            schema = output_schema("STORY")
            raw = generate(
                get_prompt("STORY"),
                inspiration, 700, response_schema=schema)
            brief = read_object(raw)
        except Exception as exc:
            log(f"WARN | original story brief | {type(exc).__name__}")
    theme = brief.get("theme") or re.sub(r"#\w+", "", str(source.get("title") or "a mystery")).strip()
    title = brief.get("title") or f"The Mystery Behind {theme}"
    bible = brief.get("character_bible") or ""
    style = brief.get("visual_style") or ""
    premise = brief.get("premise") or f"A fictional protagonist encounters an unexpected mystery inspired by {theme}."
    narration = ""
    if online:
        try:
            raw = generate(
                get_prompt("NARRATION"),
                build_input("NARRATION", title=title, premise=premise, character_bible=bible,
                            visual_style=style, twist=brief.get("twist"), payoff=brief.get("payoff")),
                800, partial=True)
            narration = usable_narration(raw)
        except Exception as exc:
            log(f"WARN | fictional narration | {type(exc).__name__}")
    if not narration:
        narration = (f"Imagine a fictional world inspired by {theme}. "
                     "A curious explorer notices a detail everyone else has missed. "
                     "The clue leads to a locked room and a choice that cannot wait. "
                     "Inside, a second clue turns the whole mystery upside down. "
                     "The explorer follows the pattern and discovers that the answer was hidden in plain sight. "
                     "This time the discovery changes how the story ends.")
    segments = scene_segments(narration, 6)
    prompts = []
    if online:
        try:
            schema = output_schema("PLAN")
            raw = generate(
                get_prompt("PLAN"),
                build_input("PLAN", title=title, premise=premise, character_bible=bible,
                            visual_style=style, scene_lines=[s["text"] for s in segments]), 900, response_schema=schema)
            prompts = [s.get("prompt", "") for s in read_object(raw).get("scenes", []) if isinstance(s, dict)]
        except Exception as exc:
            log(f"WARN | fictional scenes | {type(exc).__name__}")
    scenes = []
    for i, segment in enumerate(segments):
        position = "before" if i % 2 == 0 else "after"
        subject = prompts[i] if len(prompts) == 6 and prompts[i] else f"{bible}, {segment['text']}"
        scenes.append({"number": i+1, "reference_capture": i//2+1, "position": position,
                       "narration": segment["text"],
                       "prompt": get_prompt("SCENE_IMAGE", subject=subject.strip(" ,."), style=style,
                                            framing=get_prompt("WIDE" if position == "before" else "CLOSE"))})
    hook = short_thumbnail_hook(brief.get("thumbnail_lettering"), "Hidden Clue")
    thumb = brief.get("thumbnail_visual") or f"{bible}, discovering a mysterious clue"
    thumb = get_prompt("THUMBNAIL_VISUAL", subject=thumb, style=style)
    write("visual_theme.json", {"mode": "original_fiction", "inspiration": inspiration,
          "story_brief": brief, "premise": premise, "character_bible": bible, "visual_style": style,
          "note": "Original fictional story inspired by broad themes and sampled audience interests."})
    write("thumbnail_title.json", {"original_title": source.get("title", ""), "new_title": title})
    write("thumbnail_plan.json", {"title": title, "source_brief": premise, "visual_prompt": thumb,
                                  "thumbnail_lettering": hook, "visual_feedback": {}})
    write("scene_plan.json", {"mode": "original_fiction", "narration": narration, "top_hook": hook,
                              "character_bible": bible, "visual_style": style, "scenes": scenes})
    log(f"PLAN | original fiction | {title} | {len(narration.split())} words | six scenes")

def render():
    from .thumbnail_review import render_stage, download_captures, download_source, scene_sequence
    os.environ["SHORTS_SKIP_FEEDBACK"] = "1"
    os.environ["SHORTS_CREATIVE_STORY"] = "1"
    render_stage()
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    plan_data = json.loads((OUT / "scene_plan.json").read_text(encoding="utf-8"))
    original, _, base = download_source(source)
    captures = download_captures(base)
    scene_sequence(original, captures, source, plan_data)


if __name__ == "__main__":
    {"analyze": analyze, "plan": plan, "render": render}[sys.argv[1]]()
