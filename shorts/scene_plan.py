"""Plan one physical scene using the new story and the source rendering style."""
import json
import os
import re
from pathlib import Path

from .progress import audit, log

OUT = Path("output")
SCENE_SYSTEM = """Create one original physical scene from the new title and narration.
Use the supplied rendering style consistently.
Describe the main subject, one visible action, and the surrounding environment.
Write one concise English sentence of 12–20 words.
Describe physical objects and actions visible in the scene.
Return only the JSON object with scene_visual."""

UI = re.compile(r"\b(?:banner|logo|caption|subtitle|chat|interface|screen|clock|timestamp|overlay|lettering|watermark|text|ui|live\s+stream)\b", re.I)


def valid_scene(value):
    return (isinstance(value, str) and 12 <= len(value.split()) <= 20
            and not UI.search(value) and not re.search(r"[\d\n]", value))


def fallback_scene(title, narration, style):
    # Prefer a physical sentence from the story when available.
    for sentence in re.split(r"(?<=[.!?])\s+", narration):
        sentence = sentence.strip()
        if valid_scene(sentence) and re.search(
                r"\b(?:avatar|person|people|character|town|city|forest|car|building|animal|landscape)\b",
                sentence, re.I):
            return sentence
    context = (title + " " + narration).lower()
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
    from .style_reference import style_cue
    from .plan import generate, read_object

    report = json.loads((OUT / "interest_review.json").read_text(encoding="utf-8"))
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    title = str(report.get("title_generation", {}).get("title") or "")
    narration = str(report.get("narration", {}).get("text") or "")
    style_data = json.loads((OUT / "style_plan.json").read_text(encoding="utf-8"))
    style, palette = style_data["rendering_style"], style_data["palette"]
    data = {"title": title, "narration": narration, "rendering_style": style}
    scene = ""
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            schema = {"type": "object", "properties": {"scene_visual": {"type": "string"}},
                      "required": ["scene_visual"], "additionalProperties": False}
            raw = generate(SCENE_SYSTEM, data, 100, response_schema=schema, temperature=0.3)
            scene = str(read_object(raw).get("scene_visual") or "").strip()
        except Exception as exc:
            log(f"WARN | scene planning | {type(exc).__name__}")
    fallback = not valid_scene(scene)
    if fallback:
        scene = fallback_scene(title, narration, style)
    result = {"rendering_style": style, "palette": palette, "scene_visual": scene,
              "used_fallback": fallback}
    audit("single_scene_plan", input=data, **result)
    (OUT / "scene_plan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"SCENE | {scene} | fallback={fallback}")


if __name__ == "__main__":
    import sys
    extract_style() if "--style-only" in sys.argv else main()
