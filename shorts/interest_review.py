"""Analyze audience interest from the source title and public comments only."""
import json
import os
from pathlib import Path
from .plan import generate, read_object
from .prompts import build_input, get_prompt, output_schema
from .progress import log
from .visual_review import collect_comments

OUT = Path("output")


def plan():
    OUT.mkdir(exist_ok=True)
    source = json.loads((OUT / "source.json").read_text(encoding="utf-8"))
    collected = collect_comments(source.get("video_id"))
    comments = sorted(collected["comments"], key=lambda c: (c["likes"], c["replies"]), reverse=True)
    sample = [{"text": c["text"], "likes": c["likes"], "replies": c["replies"]}
              for c in comments[:12]]
    title = source.get("title", "")
    log(f"COLLECTION | video={source.get('video_id', 'unknown')} | collected={len(comments)} | selected={len(sample)}")
    result = {}
    if os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            inputs = build_input("INTEREST_REVIEW", original_title=title, comments=sample)
            raw = generate(get_prompt("INTEREST_REVIEW"), inputs, 1100,
                           response_schema=output_schema("INTEREST_REVIEW"))
            result = read_object(raw) or {}
        except Exception as exc:
            log(f"WARN | audience analysis | {type(exc).__name__}")
    if not sample:
        result["interest_points"] = []
        result["limitations"] = "No usable public comments were available; audience interest cannot be established."
    result.setdefault("title_framing", "Title analysis unavailable.")
    result.setdefault("interest_points", [])
    result.setdefault("limitations", "Analysis unavailable or incomplete. Sampled comments are not representative of all viewers.")
    report = {"original_title": title, "comment_status": collected["status"],
              "sample_size": len(sample), "collected_count": len(comments),
              "comment_sample": sample, "analysis": result}
    (OUT / "interest_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Audience Interest Analysis", "", "## Original title", title, "",
             "## Title framing", result["title_framing"], "", "## Interest points"]
    for i, point in enumerate(result["interest_points"], 1):
        lines.extend([f"### {i}. {point.get('point', '')}",
                      "Evidence: " + point.get("evidence", ""),
                      "Why it may interest viewers: " + point.get("why_it_matters", ""), ""])
    if not result["interest_points"]:
        lines.append("No supported interest points identified.")
    lines.extend(["", "## Limitations", result["limitations"],
                  f"Comment sample: {len(sample)} of {len(comments)} collected; status: {collected['status']}."])
    (OUT / "interest_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(f"INPUT TITLE | {title}")
    for index, comment in enumerate(sample, 1):
        log(f"INPUT COMMENT {index} | likes={comment['likes']} | {comment['text']}")
    log(f"TITLE FRAMING | {result['title_framing']}")
    for point in result["interest_points"]:
        log(f"INTEREST POINT | {point.get('point', '')} | evidence: {point.get('evidence', '')} | why: {point.get('why_it_matters', '')}")
    log(f"LIMITATIONS | {result['limitations']}")
    log(f"INTEREST | {len(sample)} comments | {len(result['interest_points'])} points")


if __name__ == "__main__":
    plan()
