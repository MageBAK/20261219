"""Create a self-contained visual prompt for text-to-image thumbnails."""
import re
from .plan import generate
from .prompts import FLAG_THUMBNAIL, build_input, get_prompt
from .progress import audit, log


def direction(title, narration, analysis, original_title):
    context = f"{title} {original_title} {analysis.get('point', '')} {analysis.get('evidence', '')}"
    if (re.search(r"\b(UK|Britain|British)\b", context, re.I)
            and re.search(r"\bAustralia(?:n)?\b", context, re.I)
            and re.search(r"\bflag(?:ged|s)?\b", context, re.I)):
        prompt = FLAG_THUMBNAIL
    else:
        inputs = build_input("FRESH_THUMBNAIL", new_title=title,
                             narration=narration, interest_point=analysis.get("point", ""))
        try:
            prompt = generate(get_prompt("FRESH_THUMBNAIL"), inputs, 120,
                              partial=True, raw_output=True).strip()
            prompt = prompt.splitlines()[0].strip() if prompt else ""
        except Exception as exc:
            log(f"WARN | fresh visual direction | {type(exc).__name__}")
            prompt = ""
        if not prompt:
            prompt = f"{title}, clear central subject, dramatic studio lighting, vertical composition, no text"
    audit("fresh_thumbnail_direction", prompt=prompt)
    log(f"THUMBNAIL DIRECTION | {prompt}")
    return prompt
