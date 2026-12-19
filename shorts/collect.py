"""Rank US chart candidates using view velocity, engagement, freshness and chart position."""
import json
import os
import re
from bisect import bisect_left, bisect_right
from datetime import datetime, timedelta, timezone
from urllib.parse import urlencode
from urllib.request import urlopen

from .progress import log


WEIGHTS = {"velocity": 0.60, "engagement": 0.20, "freshness": 0.15, "rank": 0.05}


def duration_seconds(value):
    match = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", value)
    if not match:
        return 0
    return sum(int(n or 0) * unit for n, unit in zip(match.groups(), (86400, 3600, 60, 1)))


def english(snippet):
    language = snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage")
    if language:
        return language.lower().split("-")[0] == "en"
    title = snippet.get("title", "")
    words = set(re.findall(r"[a-z]+", title.lower()))
    return title.isascii() and bool(words & {"the", "a", "an", "is", "this", "that", "of",
                                              "to", "in", "and", "for", "with", "how", "why"})


def count(value):
    try:
        return max(0, int(value)) if value is not None else None
    except (TypeError, ValueError, OverflowError):
        return None


def percentiles(values):
    """Average ranks for ties; missing values and a single observation are neutral."""
    ordered = sorted(v for v in values if v is not None)
    if len(ordered) < 2:
        return [0.5] * len(values)
    return [
        0.5 if v is None else
        ((bisect_left(ordered, v) + bisect_right(ordered, v) - 1) / 2) / (len(ordered) - 1)
        for v in values
    ]


def select(items, now, start_rank=1, eligible_only=True):
    candidates = []
    for position, item in enumerate(items):
        rank = start_rank + position
        try:
            snippet = item["snippet"]
            published = datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00"))
            age = (now - published).total_seconds() / 3600
            duration = duration_seconds(item["contentDetails"]["duration"])
            eligible = (0 <= age <= 24 and 0 < duration <= 60
                        and snippet.get("liveBroadcastContent", "none") == "none" and english(snippet))
            if age < 0 or (eligible_only and not eligible):
                continue
            stats = item.get("statistics") or {}
            views = count(stats.get("viewCount"))
            likes = count(stats.get("likeCount"))
            comments = count(stats.get("commentCount"))
            velocity = views / max(age, 1.0) if views is not None else None
            engagement = ((likes or 0) + 3 * (comments or 0) + 3) / (views + 100) \
                if views is not None and (likes is not None or comments is not None) else None
            candidates.append({
                "video_id": item["id"], "chart_rank": rank, "title": snippet["title"],
                "description": (snippet.get("description") or "")[:1000],
                "published_at": snippet["publishedAt"], "category_id": snippet.get("categoryId"),
                "duration_seconds": duration,
                "source_url": "https://www.youtube.com/watch?v=" + item["id"],
                "thumbnail_url": max((snippet.get("thumbnails") or {}).values(),
                    key=lambda t: (t.get("width") or 0) * (t.get("height") or 0), default={}).get("url")
                    or f"https://i.ytimg.com/vi/{item['id']}/hqdefault.jpg",
                "statistics": {"views": views, "likes": likes, "comments": comments},
                "_velocity": velocity, "_engagement": engagement,
                "_freshness": max(0.0, 1 - age / 24),
                "_rank": max(0.0, 1 - position / max(len(items) - 1, 1)),
            })
        except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
            log(f"SKIP | chart rank {rank} | incomplete metadata")
    if not candidates:
        return None
    velocity_scores = percentiles([c["_velocity"] for c in candidates])
    engagement_scores = percentiles([c["_engagement"] for c in candidates])
    for c, v, e in zip(candidates, velocity_scores, engagement_scores):
        components = {"velocity": v, "engagement": e,
                      "freshness": c["_freshness"], "rank": c["_rank"]}
        c["weighted_score"] = round(100 * sum(WEIGHTS[k] * value for k, value in components.items()), 4)
        c["score_components"] = {k: round(value, 6) for k, value in components.items()}
    candidates.sort(key=lambda c: (-c["weighted_score"], -(c["statistics"]["views"] or 0), c["chart_rank"]))
    for c in candidates[:5]:
        log(f"RANK | chart {c['chart_rank']} | score {c['weighted_score']:.2f} | {c['title']}")
    winner = candidates[0]
    for key in ("_velocity", "_engagement", "_freshness", "_rank"):
        winner.pop(key, None)
    return winner


def input_source():
    title = os.environ.get("SHORTS_TOPIC", "").strip() or "How a paper airplane glides"
    return {"title": title, "description": "", "category_id": "27",
            "selection_reason": "input topic; no chart claim"}


def collect():
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        log("WARNING | YouTube key missing; using input topic")
        return input_source()
    params = {"part": "snippet,contentDetails,statistics", "chart": "mostPopular",
              "regionCode": "US", "maxResults": 50, "key": key}
    try:
        with urlopen("https://www.googleapis.com/youtube/v3/videos?" + urlencode(params),
                     timeout=30) as response:
            data = json.load(response)
        items = data.get("items", [])
        result = select(items, datetime.now(timezone.utc))
        if result:
            return result
        log("INFO | no eligible US chart Shorts; checking recent short-duration candidates")
        now = datetime.now(timezone.utc)
        search_params = {
            "part": "id", "type": "video", "regionCode": "US", "relevanceLanguage": "en",
            "videoDuration": "short", "publishedAfter": (now - timedelta(hours=24)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "order": "viewCount", "maxResults": 50, "key": key,
        }
        with urlopen("https://www.googleapis.com/youtube/v3/search?" + urlencode(search_params),
                     timeout=30) as response:
            search = json.load(response)
        ids = [entry.get("id", {}).get("videoId") for entry in search.get("items", [])]
        ids = [video_id for video_id in ids if video_id]
        if ids:
            details_params = {"part": "snippet,contentDetails,statistics", "id": ",".join(ids), "key": key}
            with urlopen("https://www.googleapis.com/youtube/v3/videos?" + urlencode(details_params),
                         timeout=30) as response:
                details = json.load(response).get("items", [])
            order = {video_id: index for index, video_id in enumerate(ids)}
            details.sort(key=lambda item: order.get(item.get("id"), len(ids)))
            result = select(details, now)
            if result:
                result["selection_reason"] = "recent US short-duration search; ranked from videos.list statistics"
                result["rank_source"] = "search viewCount order"
                return result
        log("WARN | no eligible short-duration video; using configured input topic")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        log(f"WARNING | YouTube request failed | {type(exc).__name__}; using input topic")
    log("WARNING | using input topic")
    return input_source()
