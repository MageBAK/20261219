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


def validate_title(raw, source_title, point):
    title = str(raw or "").strip()
    if not title or "\n" in title or "\r" in title:
        return "", "empty or multiline"
    if not 40 <= len(title) <= 60:
        return "", "length outside 40–60 characters"
    if not re.fullmatch(r"[A-Za-z0-9 :?',\-]+", title):
        return "", "unsupported characters"
    if BANNED.search(title):
        return "", "banned clickbait"
    stop = {"the", "this", "that", "with", "from", "into", "what", "when", "how",
            "their", "they", "there", "your", "have", "just", "about"}
    words = lambda value: {w.casefold() for w in re.findall(r"[A-Za-z]+", value)
                           if len(w) >= 3 and w.casefold() not in stop}
    if not words(title).intersection(words(source_title + " " + point)):
        return "", "no shared subject words"
    return title, ""


def generate_title(original_title, analysis):
    attempts = []
    if not analysis.get("point", "").strip() or os.environ.get("SHORTS_OFFLINE") == "1":
        return {"title": None, "status": "no supported interest point or offline", "attempts": attempts}
    inputs = build_input("TITLE_CREATIVE", original_title=original_title,
                         interest_point=analysis["point"], evidence=analysis.get("evidence", ""),
                         why_it_matters=analysis.get("why_it_matters", ""))
    for index, profile in enumerate(TITLE_SAMPLING, 1):
        try:
            raw = generate(get_prompt("TITLE_CREATIVE"), inputs, 48, sampling=profile)
        except Exception as exc:
            log(f"WARN | title generation | {type(exc).__name__}")
            return {"title": None, "status": "engine unavailable", "attempts": attempts}
        title, reason = validate_title(raw, original_title, analysis["point"])
        attempt = {"number": index, "sampling": profile, "raw": raw, "rejection": reason}
        attempts.append(attempt)
        audit("title_attempt", **attempt)
        log(f"TITLE ATTEMPT {index} | temperature={profile['temperature']} | "
            f"{'accepted' if title else reason} | {raw}")
        if title:
            return {"title": title, "status": "accepted", "attempts": attempts}
    return {"title": None, "status": "all profiles rejected", "attempts": attempts}


def plan():
    OUT.mkdir(exist_ok=True)
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    collected = collect_comments(source.get("video_id"))
    comments = sorted(collected["comments"], key=lambda c: (c["likes"], c["replies"]), reverse=True)
    sample = [{"text": c["text"], "likes": c["likes"], "replies": c["replies"]}
              for c in comments[:1]]
    title = source.get("title", "")
    log(f"COLLECTION | video={source.get('video_id', 'unknown')} | collected={len(comments)} | selected={len(sample)}")
    result = {"point": "", "evidence": "", "why_it_matters": "No usable comment was available."}
    if sample and os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            inputs = build_input("INTEREST_REVIEW", original_title=title, comments=sample)
            raw = generate(get_prompt("INTEREST_REVIEW"), inputs, 350,
                           response_schema=output_schema("INTEREST_REVIEW"), sampling=ANALYSIS_SAMPLING)
            audit("analysis_sampling", sampling=ANALYSIS_SAMPLING)
            log("ANALYSIS PROFILE | temperature=0.05 | top_p=0.1 | presence=0")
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
    title_result = generate_title(title, result)
    report = {"original_title": title, "title_generation": title_result, "comment_status": collected["status"],
              "sample_size": len(sample), "collected_count": len(comments),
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
