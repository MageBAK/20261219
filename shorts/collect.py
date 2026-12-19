"""Select the highest-ranked eligible US chart item."""
import json
import os
import re
import time
from datetime import datetime, timedelta, timezone
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from .progress import log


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


def select(items, now, start_rank=1):
    cutoff = now - timedelta(hours=24)
    for rank, item in enumerate(items, start_rank):
        try:
            snippet = item["snippet"]
            published = datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00"))
            duration = duration_seconds(item["contentDetails"]["duration"])
            if (cutoff <= published <= now and 0 < duration <= 60
                    and snippet.get("liveBroadcastContent", "none") == "none" and english(snippet)):
                return {"video_id": item["id"], "chart_rank": rank, "title": snippet["title"],
                        "description": snippet.get("description", "")[:1000],
                        "published_at": snippet["publishedAt"], "category_id": snippet.get("categoryId"),
                        "duration_seconds": duration,
                        "source_url": "https://www.youtube.com/watch?v=" + item["id"]}
        except (KeyError, TypeError, ValueError):
            log(f"SKIP | chart rank {rank} | incomplete metadata")
    return None


def input_source():
    title = os.environ.get("SHORTS_TOPIC", "").strip() or "How a paper airplane glides"
    return {"title": title, "description": "", "category_id": "27",
            "selection_reason": "input topic; no chart claim"}


def collect():
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        log("WARNING | YouTube key missing; using input topic")
        return input_source()
    params = {"part": "snippet,contentDetails", "chart": "mostPopular",
              "regionCode": "US", "maxResults": 50, "key": key}
    try:
        with urlopen("https://www.googleapis.com/youtube/v3/videos?" + urlencode(params),
                     timeout=30) as response:
            data = json.load(response)
        items = data.get("items", [])
        result = select(items, datetime.now(timezone.utc))
        if result:
            return result
        log("WARNING | no chart entry met the target filters")
        for rank, item in enumerate(items, 1):
            snippet = item.get("snippet") or {}
            if snippet.get("title"):
                return {"video_id": item.get("id", ""), "chart_rank": rank,
                        "title": snippet["title"], "description": snippet.get("description", "")[:1000],
                        "category_id": snippet.get("categoryId"), "published_at": snippet.get("publishedAt"),
                        "selection_reason": "chart fallback; target filters not met"}
    except (OSError, ValueError, TypeError, KeyError) as exc:
        log(f"WARNING | YouTube request failed | {type(exc).__name__}; using input topic")
    log("WARNING | using input topic")
    return input_source()
