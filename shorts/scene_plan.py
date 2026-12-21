"""Plan one physical scene using the new story and the source rendering style."""
import json
import os
import re
from pathlib import Path

from .progress import audit, log

OUT = Path("output")
SCENE_SYSTEM = """Plan one physical scene from the new title and narration.
Use the supplied rendering style.
Return three short English phrases in JSON:
subject: one main visible subject, 2–6 words
action: one physical action by that subject, 2–6 words
setting: one background location, 2–6 words
Describe one moment. Use concrete objects and physical actions."""

UI = re.compile(r"\b(?:banner|logo|caption|subtitle|chat|interface|screen|clock|timestamp|overlay|lettering|watermark|text|ui|live\s+stream)\b", re.I)


RENDER_TERMS = re.compile(r"\b(?:3D|2D|8K|4K|1080p|720p)\b", re.I)
TIMESTAMP = re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")
WRITTEN = re.compile(r"\b(?:neon\s+signs?|signs?\s+(?:flash|reading)|written|slogan|spells?\s+out)\b|[\"“”]", re.I)


def scene_rejection(value):
    if not isinstance(value, str) or not value.strip():
        return "empty"
    if TIMESTAMP.search(value):
        return "timestamp"
    if UI.search(value) or WRITTEN.search(value):
        return "interface"
    if re.search(r"\b[A-Za-z]+\d+\w*|\b\d+[A-Za-z]+\w*", RENDER_TERMS.sub("", value)):
        return "numeric"
    if not 6 <= len(value.split()) <= 20:
        return "word_count"
    if len(value.splitlines()) > 1:
        return "multiline"
    return ""


def valid_scene(value):
    return not scene_rejection(value)


def fallback_scene(title, narration, style):
    # Narration can discuss missing information. Only reuse a sentence
    # when it explicitly describes a visible action and physical subject.
    for sentence in re.split(r"(?<=[.!?])\s+", narration):
        sentence = sentence.strip()
        if (valid_scene(sentence)
            and not re.search(r"\b(?:no|not|unknown|unclear|metadata|title|description|word|phrase)\b", sentence, re.I)
            and re.search(r"\b(?:avatar|person|character|animal|car)\b", sentence, re.I)
            and re.search(r"\b(?:walks|runs|looks|watches|stands|holds|explores|moves|turns)\b", sentence, re.I)):
            return sentence
    context = (title + " " + narration).lower()
    if "roblox" in style.lower() and ("town" in context or "city" in context):
        return "A curious blocky avatar explores a colorful game town with warm evening light."
    if "town" in context or "city" in context:
        subject = "a blocky avatar" if "roblox" in style.lower() else "a curious figure"
        return f"A {subject[2:] if subject.startswith('a ') else subject} explores a lively town square surrounded by colorful buildings."
    if "roblox" in style.lower():
        return "A blocky avatar explores a colorful game environment with vivid lighting and richly detailed surroundings."
    return "A curious figure explores a richly detailed environment with dramatic lighting and a clear sense of depth."


def extract_style():
    from PIL import Image
    from .style_reference import style_cue
    from .thumbnail_review import thumbnail_palette
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    original = None
    try:
        with Image.open(OUT / "source-thumbnail.jpg") as image:
            original = image.convert("RGB")
    except OSError:
        pass
    try:
        style = style_cue(original, source)
        palette = thumbnail_palette(original)
    finally:
        if original is not None:
            original.close()
    (OUT / "style_plan.json").write_text(json.dumps({"rendering_style": style, "palette": palette}, ensure_ascii=False), encoding="utf-8")


def main():
    from PIL import Image
    from .plan import generate, read_object

    report = json.loads((OUT / "interest_review.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    title = str(report.get("title_generation", {}).get("title") or "")
    narration = str(report.get("narration", {}).get("text") or "")
    style_data = json.loads((OUT / "style_plan.json").read_text(encoding="utf-8"))
    style, palette = style_data["rendering_style"], style_data["palette"]
    data = {"title": title, "narration": narration, "rendering_style": style}
    scene = ""
    slots = {}
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            keys = ("subject", "action", "setting")
            schema = {"type": "object", "properties": {k: {"type": "string"} for k in keys},
                      "required": list(keys), "additionalProperties": False}
            raw = generate(SCENE_SYSTEM, data, 100, response_schema=schema, temperature=0.3)
            obj = read_object(raw)
            slots = {key: str(obj.get(key) or "").strip(" .,") for key in keys}
            if all(2 <= len(value.split()) <= (10 if key == "action" else 8)
                   and not UI.search(value) and not WRITTEN.search(value)
                   and not TIMESTAMP.search(value) for key, value in slots.items()):
                scene = " ".join(slots[key] for key in keys)
        except Exception as exc:
            log(f"WARN | scene planning | {type(exc).__name__}")
    rejected_scene = scene
    reason = scene_rejection(scene) or ""
    if not scene and slots:
        reason = "invalid_slots"
    fallback = bool(reason)
    if fallback:
        scene = fallback_scene(title, narration, style)
    result = {"rendering_style": style, "palette": palette, "scene_visual": scene,
              "used_fallback": fallback, "rejection_reason": reason, "model_scene": rejected_scene, "slots": slots}
    audit("single_scene_plan", input=data, **result)
    (OUT / "scene_plan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"SCENE | {scene} | fallback={fallback}")


if __name__ == "__main__":
    import sys
    extract_style() if "--style-only" in sys.argv else main()
