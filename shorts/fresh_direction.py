"""Assemble category-independent top/bottom thumbnail directions."""
import re
from .prompts import UNIVERSAL_SPLIT, PANEL_IMAGE
from .progress import audit, log


def clean_subject(value, fallback):
    value = str(value or "").strip()
    value = re.sub(r"[,;:\n\r]+", " ", value)
    value = re.sub(r"\b(?:labeled|labelled|marked|written|reading)\b.*", "", value, flags=re.I)
    value = re.sub(r"^(?:top|bottom)(?: half)?\s*", "", value, flags=re.I)
    return " ".join((value or fallback).split()[:24]).strip(" .")


def visual_subjects(title, analysis, original_title):
    top = clean_subject(analysis.get("visual_top"), title or original_title)
    bottom = clean_subject(analysis.get("visual_bottom"),
                           analysis.get("point") or original_title or title)
    # Preserve explicit named comparisons in flag quizzes even if visual descriptions drift.
    if re.search(r"\bflags?\b", str(original_title), re.I):
        match = re.search(r"\bcall(?:ing|ed)?\s+(?:the\s+)?([A-Za-z ]+?)\s+['\"]([A-Za-z ]+)['\"]",
                          str(analysis.get("evidence", "")), re.I)
        if match:
            names = [part.strip() for part in match.groups()]
            descriptions = {
                "uk": "United Kingdom Union Jack, red upright cross over white diagonal crosses on navy",
                "united kingdom": "United Kingdom Union Jack, red upright cross over white diagonal crosses on navy",
                "australia": "Australian national flag, navy field, Union Jack upper left, white stars on right and lower left",
            }
            top, bottom = (descriptions.get(name.casefold(), f"national flag of {name}") for name in names)
    return top, bottom


def direction(title, narration, analysis, original_title):
    top, bottom = visual_subjects(title, analysis, original_title)
    if not analysis.get("visual_top") or not analysis.get("visual_bottom"):
        log("WARN | visual contrast incomplete | using available context")
    prompt = UNIVERSAL_SPLIT.format(visual_top=top, visual_bottom=bottom)
    audit("universal_thumbnail_direction", visual_top=top, visual_bottom=bottom, prompt=prompt)
    log(f"THUMBNAIL DIRECTION | top={top[:72]} | bottom={bottom[:72]}")
    return prompt

def panel_prompt(subject, fallback):
    return PANEL_IMAGE.format(subject=clean_subject(subject, fallback))
