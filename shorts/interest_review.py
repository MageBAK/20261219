"""Analyze audience interest from the source title and public comments only."""
import json
import os
import re
from pathlib import Path
from .plan import generate, read_object
from .prompts import build_input, get_prompt, output_schema, TITLE_SAMPLING, ANALYSIS_SAMPLING
from .progress import audit, log
from .visual_review import collect_comments

OUT = Path("output")


BANNED = re.compile(
    r"\b(?:insane|unbelievable|shocking|epic|fail|mind[- ]blowing|gone wrong|"
    r"you won't believe|watch till the end|viral|crazy|hilarious|funny)\b", re.I)


def validate_title(raw):
    title = str(raw or "").strip()
    words = re.findall(r"[A-Za-z]+", title)
    if not 45 <= len(title) <= 55 or len(words) != 8:
        return "length or word-count violation"
    if not re.fullmatch(r"[A-Za-z]+ [A-Za-z]+: [A-Za-z]+(?: [A-Za-z]+){5}\?", title):
        return "punctuation or structure violation"
    initials = [word[0].lower() for word in words]
    consonants = set("bcdfghjklmnpqrstvwxyz")
    if initials[0] != initials[1] or initials[0] not in consonants:
        return "hook alliteration violation"
    if not any(initials.count(letter) >= 3 for letter in consonants):
        return "three-word alliteration violation"
    if BANNED.search(title):
        return "banned clickbait"
    return ""


def generate_title(original_title, analysis, comment):
    if os.environ.get("SHORTS_OFFLINE") == "1" or not comment:
        return {"title": None, "status": "offline or no comment", "attempts": []}
    inputs = build_input("TITLE_CREATIVE", original_title=original_title,
                         interest_point=analysis.get("point", ""),
                         evidence=analysis.get("evidence") or comment,
                         why_it_matters=analysis.get("why_it_matters", ""))
    profile = TITLE_SAMPLING[0]
    try:
        raw = generate(get_prompt("TITLE_CREATIVE"), inputs, 32, sampling=profile,
                       partial=True, raw_output=True)
    except Exception as exc:
        log(f"WARN | title generation | {type(exc).__name__}")
        return {"title": None, "status": "engine error", "attempts": []}
    rejection = validate_title(raw)
    attempt = {"number": 1, "sampling": profile, "raw": raw, "rejection": rejection}
    audit("title_attempt", **attempt)
    log(f"TITLE ATTEMPT 1 | {rejection or 'accepted'} | {raw}")
    return {"title": None if rejection else raw.strip(),
            "status": "rejected" if rejection else "accepted", "attempts": [attempt]}


def plan():
    OUT.mkdir(exist_ok=True)
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    collected = collect_comments(source.get("video_id"))
    comments = sorted(collected["comments"], key=lambda c: (c["likes"], c["replies"]), reverse=True)
    sample = [{"text": c["text"], "likes": c["likes"], "replies": c["replies"]}
              for c in comments[:1]]
    title = source.get("title", "")
    log(f"COLLECTION | video={source.get('video_id', 'unknown')} | collected={len(comments)} | selected={len(sample)}")
    raw = ""
    result = {"point": "", "evidence": "", "why_it_matters": "No usable comment was available."}
    if sample and os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            inputs = build_input("INTEREST_REVIEW", original_title=title, comments=sample)
            raw = generate(get_prompt("INTEREST_REVIEW"), inputs, 96,
                           sampling=ANALYSIS_SAMPLING, partial=True, raw_output=True)
            log(f"ANALYSIS RAW | {raw}")
            audit("analysis_sampling", sampling=ANALYSIS_SAMPLING)
            log("ANALYSIS PROFILE | temperature=0.05 | top_p=0.05 | top_k=5 | presence=1.2")
            parsed = read_object(raw) or {}
            if all(isinstance(parsed.get(k), str) for k in result):
                result = {k: parsed[k] for k in result}
            else:
                result["why_it_matters"] = "The model did not return a complete analysis."
        except Exception as exc:
            log(f"WARN | audience analysis | {type(exc).__name__}")
            result["why_it_matters"] = "Audience analysis was unavailable."
    elif sample:
        result["why_it_matters"] = "Audience analysis was offline."
    title_result = generate_title(title, result, sample[0]["text"] if sample else "")
    report = {"original_title": title, "title_generation": title_result, "comment_status": collected["status"],
              "analysis_raw": raw, "sample_size": len(sample), "collected_count": len(comments),
              "comment_sample": sample, "analysis": result}
    (OUT / "interest_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Audience Interest Analysis", "", "## Original title", title, "",
             "## Selected comment", sample[0]["text"] if sample else "Unavailable", "",
             "## Main interest point", result["point"] or "Insufficient relevant evidence", "",
             "## Evidence", result["evidence"], "", "## Possible appeal", result["why_it_matters"], "",
             "This analysis reflects one comment and cannot establish audience consensus.",
             "", "## New title", title_result["title"] or "No valid title generated.",
             "", "## Title generation status", title_result["status"]]
    (OUT / "interest_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"INPUT TITLE | {title}")
    if sample:
        log(f"INPUT COMMENT | likes={sample[0]['likes']} | {sample[0]['text']}")
    log(f"INTEREST POINT | {result['point'] or 'insufficient evidence'} | evidence: {result['evidence']} | why: {result['why_it_matters']}")


if __name__ == "__main__":
    plan()
