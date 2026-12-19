"""Select the highest ranked eligible item from the US popular chart."""
import os
import re
from datetime import datetime, timedelta, timezone

import json
from urllib.parse import urlencode
from urllib.request import urlopen
from urllib.error import HTTPError


def duration_seconds(value):
    match = re.fullmatch(r"P(?:(\d+)D)?(?:T(?:(\d+)H)?(?:(\d+)M)?(?:(\d+)S)?)?", value)
    if not match:
        return 0
    return sum(int(n or 0) * unit for n, unit in zip(match.groups(), (86400, 3600, 60, 1)))


def english(snippet):
    language = snippet.get("defaultAudioLanguage") or snippet.get("defaultLanguage")
    if language:
        return language.lower().split("-")[0] == "en"
    # Without language metadata, accept only ASCII titles containing common English words.
    title = snippet.get("title", "")
    words = set(re.findall(r"[a-z]+", title.lower()))
    return title.isascii() and bool(words & {"the", "a", "an", "is", "this", "that", "of",
                                              "to", "in", "and", "for", "with", "how", "why"})


def select(items, now):
    cutoff = now - timedelta(hours=24)
    for rank, item in enumerate(items, 1):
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
    return None


def collect():
    key = os.environ["YOUTUBE_API_KEY"]
    params = urlencode({"part": "snippet,contentDetails", "chart": "mostPopular",
                        "regionCode": "US", "maxResults": 50, "key": key})
    try:
        with urlopen("https://www.googleapis.com/youtube/v3/videos?" + params, timeout=30) as response:
            data = json.load(response)
    except HTTPError as exc:
        raise RuntimeError(f"YouTube API returned HTTP {exc.code}") from None
    result = select(data.get("items", []), datetime.now(timezone.utc))
    if result is None:
        raise RuntimeError("No eligible English short-duration video in the first 50 chart entries")
    return result
