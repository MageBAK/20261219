"""Create an original story from metadata, comments and available thumbnail images."""
import gc
import json
import re
from pathlib import Path

from .progress import audit, log

OUT = Path("output")
VISION_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"

PROMO = re.compile(
    r"\b(?:creator\s*code|use\s+code|discount\s*code|promo\s*code|"
    r"subscribe|follow\s+(?:me|us)|join\s+(?:my|our)\s+(?:discord|community)|"
    r"sponsored\s+by|paid\s+promotion|check\s+the\s+link|link\s+in\s+description)\b",
    re.I,
)


def clean_editorial_text(value):
    """Remove sponsor/channel promotion before it can become a story fact."""
    if isinstance(value, list):
        return [clean_editorial_text(item) for item in value if clean_editorial_text(item)]
    if not isinstance(value, str):
        return value
    parts = re.split(r"(?<=[.!?])\s+|[\r\n]+", value)
    kept = [part.strip() for part in parts
            if part.strip() and not PROMO.search(part)
            and not re.search(r"\b(?:SINX6|CREATOR\s+CODE)\b", part, re.I)]
    return " ".join(kept).strip()


def midtone(image):
    """Measure the uncropped scene, excluding common letterbox margins."""
    from PIL import ImageStat
    w, h = image.size
    region = image.crop((w // 12, h // 7, w - w // 12, h - h // 7))
    return ImageStat.Stat(region.convert("L")).median[0]


def subject_view(image):
    """Give a small isolated highlight more of the VLM input, keeping some context."""
    gray = image.convert("L")
    threshold = max(48, gray.getextrema()[1] // 2)
    box = gray.point(lambda p: 255 if p > threshold else 0).getbbox()
    if not box:
        return image
    left, top, right, bottom = box
    w, h = right - left, bottom - top
    pad = max(w, h) // 3
    if (min(w, h) < 32 or w > image.width * 0.65 or h > image.height * 0.65
            or min(left, top, image.width - right, image.height - bottom) < pad):
        return image
    return image.crop((left - pad, top - pad, right + pad, bottom + pad))


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def describe(images):
    from .four_shots import QUESTIONS, content_view, observation
    observations = {}
    if not images:
        return observations
    try:
        import torch
        from transformers import AutoProcessor, AutoModelForVision2Seq
        torch.set_num_threads(2)
        processor = AutoProcessor.from_pretrained(VISION_MODEL)
        model = AutoModelForVision2Seq.from_pretrained(
            VISION_MODEL, torch_dtype=torch.float32, use_safetensors=True).eval()
    except Exception as exc:
        audit("vision_model_error", error=type(exc).__name__)
        return {name: observation(content_view(image), {}) for name, image in images}
    try:
        for name, image in images:
            view = content_view(image)
            answers = {}
            for field, question in QUESTIONS.items():
                try:
                    messages = [{"role": "user", "content": [
                        {"type": "image"}, {"type": "text", "text": question}]}]
                    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
                    prefix = {"style": '{"art_medium": "', "physical": "",
                              "text": '{"text_status": "'}[field]
                    batch = processor(text=prompt + prefix, images=[view], return_tensors="pt")
                    with torch.inference_mode():
                        tokens = model.generate(**batch, max_new_tokens=64 if field == "physical" else 112,
                                                no_repeat_ngram_size=4 if field == "physical" else 0,
                                                do_sample=False)
                    answer = processor.batch_decode(tokens[:, batch["input_ids"].shape[1]:],
                                                    skip_special_tokens=True)[0].strip()
                    answers[field] = answer if answer.startswith("{") else prefix + answer
                    audit("visual_observation", image=name, model=VISION_MODEL, view_size=view.size,
                          field=field, prompt=question, prefix=prefix, response=answer)
                except Exception as exc:
                    audit("visual_observation_error", image=name, field=field, error=type(exc).__name__)
            observations[name] = observation(view, answers)
    finally:
        del model, processor
        gc.collect()
    return observations


def main():
    from .thumbnail_review import download_source, download_captures
    from .plan import generate, read_object
    source = json.loads((OUT / "source_api.json").read_text(encoding="utf-8"))
    snippet = source.get("snippet") or {}
    metadata = {"video_id": source["id"],
                "thumbnail_url": next((v.get("url") for v in sorted(
                    (snippet.get("thumbnails") or {}).values(),
                    key=lambda v: (v.get("width") or 0) * (v.get("height") or 0), reverse=True)
                    if v.get("url")), "")}
    original, url, base = download_source(metadata)
    captures = download_captures(base, metadata.get("video_id"))
    images = ([("original", original)] if original is not None else []) + [
        ("capture_" + str(c["index"]), c["image"]) for c in captures]
    observations = describe(images)
    from .source_reframe import _rapid_ocr
    ocr_objects = {name: _rapid_ocr(image) for name, image in images}
    excluded_ocr = re.compile(
        r"\\b(?:creator\\s*code|use\\s+code|discount\\s*code|promo\\s*code|"
        r"subscribe|follow\\s+(?:me|us)|like\\s+and\\s+subscribe|"
        r"sign\\s*in|log\\s*in|unable\\s+to\\s+sign|connection\\s+failed|"
        r"try\\s+again|error|epic\\s+games|playstation\\s+network|"
        r"sponsored\\s+by|paid\\s+promotion|link\\s+in\\s+description)\\b", re.I)
    ocr_hints = list(dict.fromkeys(
        " ".join(item["text"].split()) for rows in ocr_objects.values() for item in rows
        if item.get("confidence", 0) >= 0.65 and item.get("text")
        and len(item["text"].split()) >= 2
        and not excluded_ocr.search(item["text"])
        and not re.search(r"\\b[A-Z0-9]{4,}\\b", item["text"])))
    visual = {"original_url": url, "captures": [
                  {"index": c["index"], "url": c["url"], "timestamp": c.get("timestamp"),
                   "size": list(c["image"].size)} for c in captures],
              "observations": observations, "ocr_text_objects": ocr_objects,
              "ocr_text_hints": ocr_hints,
              "note": "Native source-video frames include timestamps; storyboard fallbacks do not."}
    write("creative_visuals.json", visual)
    from .category_settings import editorial_direction
    from .four_shots import profiles, STORY, SAMPLING, story_schema, direction, visual_identifiers
    interest = json.loads((OUT / "interest_analysis.json").read_text(encoding="utf-8"))
    payload = {key: interest[key] for key in ("core_question", "conclusion", "facts", "audience_claims")}
    payload = {key: clean_editorial_text(value) for key, value in payload.items()}
    payload["facts"] = [fact for fact in payload.get("facts", []) if fact]
    payload["audience_claims"] = [claim for claim in payload.get("audience_claims", []) if claim]
    visuals, cues = profiles(observations, visual_identifiers(snippet))
    payload["visual_cues"] = cues
    payload["ocr_text_hints"] = ocr_hints
    payload["editorial_direction"] = editorial_direction(snippet.get("categoryId"))
    audit("universal_story_input", **payload)
    log("STORY | conclusion first, evidence, supporting detail, takeaway")
    try:
        raw = generate(STORY, payload, 700, response_schema=story_schema(visuals), sampling=SAMPLING)
    except (OSError, RuntimeError, ValueError) as exc:
        audit("universal_story_model_error", error=type(exc).__name__)
        raw = ""
    result = direction(read_object(raw), payload, visuals)
    first = result["shots"][0]["visual"]
    profile = {"art_medium": first.get("art_medium", ""), "character_appearance": first.get("subject", ""),
               "environment": first.get("environment", ""), "frames": visuals}
    report = {"mode": "four_shots", "video_id": source["id"], "input": payload, "visual_profile": profile, **result}
    write("vision_profile.json", profile)
    audit("universal_story_format", fallback=result["format_fallback"], missing_roles=result["missing_roles"],
          sentence_count=len(result["shots"]), words_per_sentence=[len(s["sentence"].split()) for s in result["shots"]])
    write("creative_story.json", report)
    (OUT / "creative_story.md").write_text("# " + report["title"] + "\n\n" +
        report["narration"] + "\n", encoding="utf-8")
    audit("universal_story", vision_profile=profile,
          hook=[result["top_hook_line1"], result["top_hook_line2"]], shots=result["shots"])
    log("STORY | " + report["title"])


if __name__ == "__main__":
    main()
