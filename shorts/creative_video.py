"""Build a narrated vertical video from the current creative story."""
import json
import os
from pathlib import Path
import sys
import subprocess

from .progress import audit, log, artifact_read, artifact_write

OUT = Path(".")


def direct_shots(story, thumbnail, segments):
    """Bind camera directions to the selected observations without a second LLM call."""
    from .four_shots import visual_direction
    from .universal import physical_text
    profile = story["visual_profile"]
    shots = story["shots"]
    scenes = []
    for i, segment in enumerate(segments):
        shot = shots[i] if i < len(shots) else {}
        if "visual" in shot or story.get("mode") == "six_shots":
            selected = visual_direction(shot, profile)
            visual = selected.get("visual") or {}
            scenes.append({"role": shot["role"], **selected,
                           "source_subject": visual.get("subject", ""),
                           "source_environment": visual.get("environment", ""),
                           "story_subject": profile.get("character_appearance", ""),
                           "story_environment": profile.get("environment", ""),
                           "story_style": profile.get("art_medium", "")})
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
    story = artifact_read("creative_story.json", {})
    thumbnail = artifact_read("scene_visual.json", {})
    from .timing import directed_segments
    directed = story.get("mode") == "six_shots"
    if directed and len(story.get("shots") or []) != 6:
        raise RuntimeError("Creative story must contain exactly six narration-aligned shots")
    segments = (directed_segments([s["sentence"] for s in story["shots"]]) if directed
                else scene_segments(story["narration"], count=len(story["shots"])))
    plan = direct_shots(story, thumbnail, segments)
    source = artifact_read("source_api.json", {})
    rows = [line for line in (thumbnail["lettering_top"], thumbnail["lettering_badge"]) if line]
    from .universal import local_highlight_spans
    plan["highlights"] = local_highlight_spans(segments, story["shots"])
    plan.update(top_hook=" ".join(rows), hook_lines=rows, fit_speech=True)
    if directed:
        # The 30-second deliverable includes the complete narration; no extra end card.
        plan.update(outro_seconds=0.0, directed_segments=segments, narration_target_seconds=None, narration_playback_speed=1.33)
    result = {"narration": story["narration"], "title": story["title"],
              "category_id": (source.get("snippet") or {}).get("categoryId", "24"), "plan": plan}
    artifact_write("video_plan.json", result)
    audit("video_scene_plan", **result)
    log(f"VIDEO PLAN | {len(segments)} narration-aligned scenes | TTS playback=1.33x | video follows speech duration | outro=0.0s")


def render_video():
    from .timing import prepare_speech
    from .scene_thumbnail import render as render_thumbnail
    from .render import render
    data = artifact_read("video_plan.json", {})
    category = data["category_id"]
    # End the diffusion process before loading voice/alignment models.
    subprocess.run([sys.executable, "-u", "-m", "shorts.redraw"], check=True)
    render_thumbnail()
    # Keep only the seven deliverable PNGs: one finished thumbnail and six scene images.
    for intermediate in (OUT / "thumbnail_native.png", OUT / "thumbnail_scene.png", *OUT.glob("scene_native_*.png")):
        intermediate.unlink(missing_ok=True)
    target = data["plan"].get("narration_target_seconds")
    prepare_speech(data["narration"], OUT, category, target_seconds=target, playback_speed=data["plan"].get("narration_playback_speed", 1.0))
    timing = artifact_read("speech_timing.json", {})
    if timing.get("engine") == "silent":
        raise RuntimeError("Speech synthesis failed")
    if target is not None and abs(float(timing.get("duration", 0)) - target) > 0.05:
        raise RuntimeError(f"Narration audio did not meet the {target:.1f}-second target")
    os.environ["SHORTS_SYNTH_MUSIC"] = "1"
    render(data["narration"], data["plan"], OUT, OUT, category)
    log("OUTPUT | short.mp4 | thumbnail.png | 01.png-06.png | speech.wav | background.wav | root-level images")


if __name__ == "__main__":
    {"plan": plan, "render": render_video}[sys.argv[1]]()
