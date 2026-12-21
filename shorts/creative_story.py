"""Create an original story from metadata, comments and available thumbnail images."""
import gc
import json
from pathlib import Path

from .progress import audit, log

OUT = Path("output")
VISION_MODEL = "HuggingFaceTB/SmolVLM-500M-Instruct"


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
    # Only crop a compact subject surrounded by dark space on all sides.
    pad = max(w, h) // 3
    if (min(w, h) < 32 or w > image.width * 0.65 or h > image.height * 0.65
            or min(left, top, image.width - right, image.height - bottom) < pad):
        return image
    return image.crop((left - pad, top - pad, right + pad, bottom + pad))


def write(name, data):
    (OUT / name).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def describe(images):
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
        return {name: {"error": type(exc).__name__} for name, _ in images}
    try:
        for name, image in images:
            try:
                image = image.copy().convert("RGB")
                image.thumbnail((768, 768))
                from .universal import VISION_PROMPT, STYLE_OBSERVATION_PROMPT, FIELDS
                from .plan import read_object
                def observe(view, question, max_tokens):
                    messages = [{"role": "user", "content": [
                        {"type": "image"}, {"type": "text", "text": question}]}]
                    prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
                    batch = processor(text=prompt, images=[view], return_tensors="pt")
                    with torch.inference_mode():
                        tokens = model.generate(**batch, max_new_tokens=max_tokens, do_sample=False,
                                                no_repeat_ngram_size=4)
                    answer = processor.batch_decode(tokens[:, batch["input_ids"].shape[1]:],
                                                    skip_special_tokens=True)[0].strip()
                    audit("visual_observation", image=name, model=VISION_MODEL, view_size=view.size,
                          prompt=question, response=answer)
                    return answer
                answer = observe(subject_view(image), VISION_PROMPT, 60)
                parsed = read_object(answer)
                physical = {k: parsed[k] for k in FIELDS if isinstance(parsed.get(k), str)}
                observations[name] = {"description": answer, "physical": physical, "midtone": midtone(image),
                                      "style_observation": ""}
                try:
                    observations[name]["style_observation"] = observe(image, STYLE_OBSERVATION_PROMPT, 45)
                except Exception as exc:
                    # Keep the first observation even when the optional style answer fails.
                    audit("style_observation_error", image=name, error=type(exc).__name__)
            except Exception as exc:
                observations[name] = {"error": type(exc).__name__}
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
    captures = download_captures(base)
    images = ([("original", original)] if original is not None else []) + [
        ("capture_" + str(c["index"]), c["image"]) for c in captures]
    observations = describe(images)
    visual = {"original_url": url, "captures": [{"index": c["index"], "url": c["url"]} for c in captures],
              "observations": observations, "note": "Thumbnail candidates have unknown timestamps."}
    write("creative_visuals.json", visual)
    from .universal import (identifiers, frame_evidence, interest_text, neutral_context,
                            STORY_PROMPT as JOINT_PROMPT, STORY_SCHEMA as JOINT_SCHEMA, normalize_joint, timing_answer, ambiguous_feature_answer)
    from .category_settings import profile
    category = profile(snippet.get("categoryId"))
    raw_interest = json.loads((OUT / "interest_analysis.json").read_text(encoding="utf-8")).get("point")
    names = identifiers(snippet)
    evidence = frame_evidence(observations, names)
    answer_constraint = timing_answer(raw_interest) or ambiguous_feature_answer(raw_interest)
    payload = {"core_viewer_interest": interest_text(raw_interest, names),
               "answer_constraint": answer_constraint.get("sentence", ""),
               "visual_observations": evidence,
               "video_context": neutral_context(snippet, category["category_name"]),
               "narrative_mode": category["narrative_mode"]}
    audit("universal_story_input", **payload)
    log("STORY | one joint visual-profile, narration and shot plan")
    # One Qwen generation. No story validation/retry gate: format recovery is local.
    try:
        raw = generate(JOINT_PROMPT, payload, 1750, response_schema=JOINT_SCHEMA, temperature=0.25)
    except (OSError, RuntimeError, ValueError) as exc:
        audit("universal_story_model_error", error=type(exc).__name__)
        log("WARN | joint model response unavailable; using local format completion")
        raw = ""
    result = normalize_joint(read_object(raw), evidence, names, answer_constraint)
    report = {"mode": category["narrative_mode"], "video_id": source["id"],
              "input": {"category_name": category["category_name"], "core_seed": payload["core_viewer_interest"],
                        "subject_context": payload["video_context"]}, **result}
    write("vision_profile.json", result["visual_profile"])
    write("creative_story.json", report)
    (OUT / "creative_story.md").write_text("# " + report["title"] + "\n\n" +
        report["narration"] + "\n", encoding="utf-8")
    audit("universal_story", vision_profile=result["visual_profile"],
          hook=[result["top_hook_line1"], result["top_hook_line2"]], shots=result["shots"])
    log("STORY | " + report["title"])


if __name__ == "__main__":
    main()
