"""Analyze source visuals and plan an explanatory thumbnail review."""
import gc
import json
import os
from pathlib import Path
import re
import sys

from .progress import audit, log

OUT = Path("output")
VISION_MODEL = "HuggingFaceTB/SmolVLM-256M-Instruct"


def write(name, value):
    (OUT / name).write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def analyze():
    from .thumbnail_review import download_source, download_captures
    OUT.mkdir(exist_ok=True)
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    original, url, base = download_source(source)
    captures = download_captures(base)
    inputs = ([("thumbnail", original)] if original is not None else []) + [
        (f"capture_{c['index']}", c["image"]) for c in captures]
    observations = {}
    error = None
    if inputs:
        try:
            import torch
            from transformers import AutoProcessor, AutoModelForVision2Seq
            torch.set_num_threads(2)
            processor = AutoProcessor.from_pretrained(VISION_MODEL)
            model = AutoModelForVision2Seq.from_pretrained(
                VISION_MODEL, torch_dtype=torch.float32, use_safetensors=True).eval()
            for name, image in inputs:
                try:
                    image = image.copy().convert("RGB")
                    image.thumbnail((768, 768))
                    question = ("Describe only the visible subjects, actions, setting, and striking visual details "
                                "in this image. Mention any clearly readable text only if certain. "
                                "Do not guess identities, causes, or events outside the frame. Use concise English.")
                    messages = [{"role": "user", "content": [
                        {"type": "image"}, {"type": "text", "text": question}]}]
                    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
                    batch = processor(text=prompt, images=[image], return_tensors="pt")
                    with torch.inference_mode():
                        tokens = model.generate(**batch, max_new_tokens=120, do_sample=False)
                    answer = processor.batch_decode(tokens[:, batch["input_ids"].shape[1]:],
                                                    skip_special_tokens=True)[0].strip()
                    observations[name] = {"description": answer, "method": "vision model"}
                    audit("source_visual_observation", image=name, prompt=question, response=answer)
                    log(f"VISION | {name} | {answer}")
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
    from .plan import TITLE, generate, clean_prose, usable_narration, read_object
    from .thumbnail_review import assemble_scene_prompt, shared_atmosphere, visual_brief
    from .timing import scene_segments
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    analysis = json.loads((OUT / "visual_analysis.json").read_text(encoding="utf-8"))
    observations = analysis.get("observations", {})
    evidence = {k: v["description"] for k, v in observations.items() if v.get("description")}
    context = {"original_title": source.get("title", ""), "visual_observations": evidence,
               "category_id": source.get("category_id"), "description": visual_brief(source),
               "popularity_metrics": {k: source.get(k) for k in ("chart_rank", "rank_source", "statistics", "weighted_score", "score_components", "published_at", "selection_reason")}}
    title = str(source.get("title") or "A Closer Look")
    narration = ""
    report = {}
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            raw = generate(
                "Analyze the supplied title and visual observations. Return JSON with topic, curiosity, "
                "thumbnail_strategy, likely_appeal, and uncertainty as strings. Explain what viewers might "
                "wonder and which visible details create that question. Popularity explanations are hypotheses; "
                "do not claim to know why YouTube recommended it. Distinguish observations from guesses.",
                context, 500, response_schema={"type": "object", "properties": {
                    k: {"type": "string"} for k in ("topic", "curiosity", "thumbnail_strategy",
                                                     "likely_appeal", "uncertainty")},
                    "required": ["topic", "curiosity", "thumbnail_strategy", "likely_appeal", "uncertainty"],
                    "additionalProperties": False})
            report = read_object(raw)
            raw = generate(
                "Write one specific, compelling English Shorts title using the observed subject and curiosity "
                "angle. Preserve names and numbers. Avoid generic hype and unsupported claims. Output title only.",
                {"source": context, "analysis": report}, 80)
            candidate = clean_prose(raw.splitlines()[0]) if raw else ""
            if candidate:
                title = candidate
            raw = generate(
                "Write an energetic English voiceover explaining the topic, visible action, and the question "
                "that makes it interesting. Aim for 150–170 words in 11 short sentences. Use the supplied "
                "observations and title. Treat likely appeal as a hypothesis. Do not invent events or facts. "
                "Output only spoken prose, no labels.",
                {"title": title, "description": json.dumps({"source": context, "analysis": report},
                                                           ensure_ascii=False)}, 800, partial=True)
            narration = usable_narration(raw)
        except Exception as exc:
            log(f"WARN | visual script | {type(exc).__name__}; using observed context")
    if not narration:
        visible = [v for k, v in evidence.items() if k.startswith("capture_")]
        narration = f"Here is a closer look at {title}. " + " ".join(visible[:3])
        if not visible:
            narration += " The source title gives us the topic, but the available images provide limited context."
    segments = scene_segments(narration, 6)
    prompts = []
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            schema = {"type": "object", "properties": {"scenes": {"type": "array", "minItems": 6,
                "maxItems": 6, "items": {"type": "object", "properties": {"prompt": {"type": "string"}},
                "required": ["prompt"], "additionalProperties": False}}}, "required": ["scenes"],
                "additionalProperties": False}
            raw = generate(
                "Return six ordered scene prompts in JSON. Scenes 1 and 2 use capture_1, 3 and 4 use "
                "capture_2, 5 and 6 use capture_3. Each pair shows a wide view then a distinct close detail. "
                "Describe visible subjects, actions, setting and materials. Match each narration segment. "
                "Keep the same visual identity. Do not invent facts or render text.",
                {"title": title, "observations": evidence, "analysis": report,
                 "scene_lines": [s["text"] for s in segments]}, 900, response_schema=schema)
            prompts = [s.get("prompt", "") for s in read_object(raw).get("scenes", []) if isinstance(s, dict)]
        except Exception as exc:
            log(f"WARN | visual scenes | {type(exc).__name__}")
    anchor = shared_atmosphere(source.get("category_id"), title)
    scenes = []
    for i, segment in enumerate(segments):
        index = i // 2 + 1
        position = "before" if i % 2 == 0 else "after"
        subject = prompts[i] if len(prompts) == 6 and prompts[i] else (
            evidence.get(f"capture_{index}") or evidence.get("thumbnail") or title)
        scenes.append({"number": i+1, "reference_capture": index, "position": position,
                       "narration": segment["text"],
                       "prompt": assemble_scene_prompt(subject, position, anchor, source.get("category_id"))})
    thumb = evidence.get("thumbnail") or evidence.get("capture_1") or title
    write("visual_theme.json", {"title": title, "analysis": report, "evidence": evidence,
          "popularity_note": "Appeal is a hypothesis; recommendation causes are unknown."})
    write("thumbnail_title.json", {"original_title": source.get("title", ""), "new_title": title})
    write("thumbnail_plan.json", {"title": title, "source_brief": title, "visual_prompt": thumb,
                                  "thumbnail_strategy": report.get("thumbnail_strategy", ""),
                                  "visual_feedback": {}})
    write("scene_plan.json", {"narration": narration, "top_hook": title, "scenes": scenes})
    log(f"PLAN | title={title} | {len(narration.split())} words | six scenes")


def render():
    from .thumbnail_review import render_stage, download_captures, download_source, scene_sequence
    os.environ["SHORTS_SKIP_FEEDBACK"] = "1"
    render_stage()
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    plan_data = json.loads((OUT / "scene_plan.json").read_text(encoding="utf-8"))
    original, _, base = download_source(source)
    captures = download_captures(base)
    scene_sequence(original, captures, source, plan_data)


if __name__ == "__main__":
    {"analyze": analyze, "plan": plan, "render": render}[sys.argv[1]]()
