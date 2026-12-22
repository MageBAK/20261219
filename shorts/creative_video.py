"""Build a narrated vertical video from the current creative story."""
import json
import os
from pathlib import Path
import sys

from .progress import audit, log

OUT = Path("output")


def direct_shots(story, thumbnail, segments):
    """Bind camera directions to the selected observations without a second LLM call."""
    from .four_shots import visual_direction
    from .universal import physical_text
    profile = story["visual_profile"]
    shots = story["shots"]
    scenes = []
    for i, segment in enumerate(segments):
        shot = shots[i] if i < len(shots) else {}
        if "visual" in shot or story.get("mode") == "four_shots":
            selected = visual_direction(shot, profile)
            visual = selected.get("visual") or {}
            scenes.append({"role": shot["role"], **selected,
                           "source_subject": visual.get("subject", ""),
                           "source_environment": visual.get("environment", "")})
            scenes[-1].update(narration=segment["text"], word_start=segment["word_start"],
                              word_end=segment["word_end"])
            continue
        scenes.append({"prompt": physical_text(shot.get("action")) or physical_text(segment["text"]),
                       "framing": physical_text(shot.get("framing")) or "centered medium shot",
                       "focus": shot.get("focus", "subject"), "emphasis": shot.get("emphasis", ""),
                       "shot_subject": shot.get("subject", ""), "shot_background": shot.get("background", ""),
                       "narration": segment["text"], "word_start": segment["word_start"],
                       "word_end": segment["word_end"]})
    return {"visual_profile": profile, "subject": profile["character_appearance"],
            "setting": profile["environment"], "rendering_style": profile["art_medium"],
            "scenes": scenes, "watch_pov": False, "clock_reversal": False}


def plan():
    from .timing import scene_segments
    story = json.loads((OUT / "creative_story.json").read_text(encoding="utf-8"))
    thumbnail = json.loads((OUT / "scene_visual.json").read_text(encoding="utf-8"))
    from .timing import directed_segments
    directed = story.get("mode") == "four_shots"
    segments = (directed_segments([s["sentence"] for s in story["shots"]]) if directed
                else scene_segments(story["narration"], count=len(story["shots"])))
    plan = direct_shots(story, thumbnail, segments)
    source = json.loads((OUT / "source_api.json").read_text(encoding="utf-8"))
    rows = [thumbnail["lettering_top"], thumbnail["lettering_badge"]]
    from .universal import local_highlight_spans
    plan["highlights"] = local_highlight_spans(segments, story["shots"])
    plan.update(top_hook=" ".join(rows), hook_lines=rows, fit_speech=True)
    if directed:
        plan.update(outro_seconds=1.5, directed_segments=segments)
    result = {"narration": story["narration"], "title": story["title"],
              "category_id": (source.get("snippet") or {}).get("categoryId", "24"), "plan": plan}
    (OUT / "video_plan.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    audit("video_scene_plan", **result)
    log(f"VIDEO PLAN | {len(segments)} narration-aligned scenes")


def render_video():
    from .timing import prepare_speech
    from .source_reframe import create_scene_frames
    from .render import render
    data = json.loads((OUT / "video_plan.json").read_text(encoding="utf-8"))
    category = data["category_id"]
    prepare_speech(data["narration"], OUT, category)
    timing = json.loads((OUT / "speech_timing.json").read_text(encoding="utf-8"))
    if timing.get("engine") == "silent":
        raise RuntimeError("Speech synthesis failed")
    scene_specs = data["plan"]["scenes"]
    frames = create_scene_frames(OUT, OUT / "video_images", count=len(scene_specs),
                                 scene_specs=scene_specs)
    audit("source_scene_frames", reference_used=True, generation="disabled",
          selection_method="story_visual_ref_then_observed_subject", frames=frames)
    log(f"IMAGES | {len(frames)} selected source-derived 9:16 scenes | no diffusion inference")
    os.environ["SHORTS_SYNTH_MUSIC"] = "1"
    render(data["narration"], data["plan"], OUT / "video_images", OUT, category)
    log("OUTPUT | short.mp4 | speech.wav | background.wav | source-derived video_images")


if __name__ == "__main__":
    {"plan": plan, "render": render_video}[sys.argv[1]]()
