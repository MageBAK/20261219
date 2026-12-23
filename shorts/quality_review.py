"""Bounded image-quality review for generated thumbnail panels.

Pixel metrics flag obvious technical defects. They cannot verify semantic accuracy.
"""
import numpy as np
from PIL import Image, ImageFilter
from .progress import audit, log


def assess(image):
    gray = np.asarray(image.convert("L").resize((256, 256), Image.Resampling.LANCZOS),
                      dtype=np.float32)
    contrast = float(np.std(gray))
    dx, dy = np.diff(gray, axis=1), np.diff(gray, axis=0)
    edge = float((np.mean(np.abs(dx)) + np.mean(np.abs(dy))) / 2)
    lap = (gray[1:-1, :-2] + gray[1:-1, 2:] + gray[:-2, 1:-1]
           + gray[2:, 1:-1] - 4 * gray[1:-1, 1:-1])
    # Dense isolated high-frequency variation can indicate grain.
    noise = float(np.median(np.abs(lap)))
    clipped = float(np.mean((gray < 4) | (gray > 251)))
    issues = []
    if contrast < 14:
        issues.append("low_contrast")
    if edge < 2.0:
        issues.append("soft_or_blank")
    if noise > 20:
        issues.append("high_frequency_noise")
    if clipped > .65:
        issues.append("extreme_clipping")
    score = min(contrast / 25, 1) + min(edge / 4, 1) - min(noise / 40, 1) - clipped
    return {"score": round(score, 3), "contrast": round(contrast, 2),
            "edge": round(edge, 2), "noise": round(noise, 2),
            "clipped": round(clipped, 3), "issues": issues}


def reviewed_panel(generate, position, seed, attempts=3):
    """Keep the best candidate if no attempt meets the technical checks."""
    best, best_score = None, float("-inf")
    for attempt in range(max(1, attempts)):
        current = seed + attempt * 101
        image = generate(current)
        metrics = assess(image)
        # Try a mild denoise before paying for another generation. Preserve
        # the original if filtering removes too much edge detail.
        if metrics["issues"] == ["high_frequency_noise"]:
            filtered = image.filter(ImageFilter.MedianFilter(3))
            filtered_metrics = assess(filtered)
            if (filtered_metrics["score"] > metrics["score"]
                    and filtered_metrics["edge"] >= metrics["edge"] * 0.85):
                image.close()
                image, metrics = filtered, filtered_metrics
                audit("panel_denoise", panel=position, attempt=attempt+1, **metrics)
            else:
                filtered.close()
        audit("panel_quality", panel=position, attempt=attempt+1, seed=current, **metrics)
        log(f"QUALITY | {position} | attempt={attempt+1}/{max(1, attempts)} | score={metrics['score']} | issues={','.join(metrics['issues']) or 'none'}")
        if not metrics["issues"]:
            if best is not None:
                best.close()
            return image
        if metrics["score"] > best_score:
            if best is not None:
                best.close()
            best, best_score = image, metrics["score"]
        else:
            image.close()
    log(f"WARN | {position} | quality attempts exhausted; using best candidate")
    return best
