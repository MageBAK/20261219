"""Assemble category-independent top/bottom thumbnail directions."""
import re
from .prompts import UNIVERSAL_SPLIT, PANEL_IMAGE
from .progress import audit, log


def clean_subject(value, fallback):
    value = str(value or "").strip()
    value = re.sub(r"[,;:\n\r]+", " ", value)
    value = re.sub(r"\b(?:labeled|labelled|marked|written|reading)\b.*", "", value, flags=re.I)
    value = re.sub(r"^(?:top|bottom)(?: half)?\s*", "", value, flags=re.I)
    return " ".join((value or fallback).split()[:12]).strip(" .")


def direction(title, narration, analysis, original_title):
    top = clean_subject(analysis.get("visual_top"), title or original_title)
    bottom = clean_subject(analysis.get("visual_bottom"),
                           analysis.get("point") or original_title or title)
    if not analysis.get("visual_top") or not analysis.get("visual_bottom"):
        log("WARN | visual contrast incomplete | using available context")
    prompt = UNIVERSAL_SPLIT.format(visual_top=top, visual_bottom=bottom)
    audit("universal_thumbnail_direction", visual_top=top, visual_bottom=bottom, prompt=prompt)
    log(f"THUMBNAIL DIRECTION | {prompt}")
    return prompt

def panel_prompt(subject, fallback):
    return PANEL_IMAGE.format(subject=clean_subject(subject, fallback))
