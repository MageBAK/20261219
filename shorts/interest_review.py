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
              for c in comments[:1]]
    title = source.get("title", "")
    log(f"COLLECTION | video={source.get('video_id', 'unknown')} | collected={len(comments)} | selected={len(sample)}")
    result = {"point": "", "evidence": "", "why_it_matters": "No usable comment was available."}
    if sample and os.environ.get("SHORTS_OFFLINE") != "1":
        try:
            inputs = build_input("INTEREST_REVIEW", original_title=title, comments=sample)
            raw = generate(get_prompt("INTEREST_REVIEW"), inputs, 350,
                           response_schema=output_schema("INTEREST_REVIEW"), temperature=0.3)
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
    report = {"original_title": title, "comment_status": collected["status"],
              "sample_size": len(sample), "collected_count": len(comments),
              "comment_sample": sample, "analysis": result}
    (OUT / "interest_review.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Audience Interest Analysis", "", "## Original title", title, "",
             "## Selected comment", sample[0]["text"] if sample else "Unavailable", "",
             "## Main interest point", result["point"] or "Insufficient relevant evidence", "",
             "## Evidence", result["evidence"], "", "## Possible appeal", result["why_it_matters"], "",
             "This analysis reflects one comment and cannot establish audience consensus."]
    (OUT / "interest_review.md").write_text("\\n".join(lines) + "\\n", encoding="utf-8")
    log(f"INPUT TITLE | {title}")
    if sample:
        log(f"INPUT COMMENT | likes={sample[0]['likes']} | {sample[0]['text']}")
    log(f"INTEREST POINT | {result['point'] or 'insufficient evidence'} | evidence: {result['evidence']} | why: {result['why_it_matters']}")


if __name__ == "__main__":
    plan()
