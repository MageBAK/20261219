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


def fetch_page(params):
    for attempt in range(1, 4):
        try:
            with urlopen("https://www.googleapis.com/youtube/v3/videos?" + urlencode(params),
                         timeout=30) as response:
                return json.load(response)
        except HTTPError as exc:
            if exc.code not in (429, 500, 502, 503, 504):
                raise RuntimeError(f"YouTube API returned HTTP {exc.code}; check key, quota and API access") from None
            reason = f"HTTP {exc.code}"
        except (URLError, TimeoutError):
            reason = "network error"
        if attempt < 3:
            log(f"RETRY | YouTube API | {reason} | attempt {attempt}/3")
            time.sleep(2 ** attempt)
    raise RuntimeError(f"YouTube API unavailable after 3 attempts ({reason})")


def collect():
    key = os.environ.get("YOUTUBE_API_KEY", "").strip()
    if not key:
        raise RuntimeError("YOUTUBE_API_KEY is missing; configure the repository Actions secret")
    params = {"part": "snippet,contentDetails", "chart": "mostPopular",
              "regionCode": "US", "maxResults": 50, "key": key}
    now = datetime.now(timezone.utc)
    scanned = 0
    seen_tokens = set()
    for page in range(1, 11):
        data = fetch_page(params)
        items = data.get("items", [])
        log(f"YOUTUBE | page {page} | {len(items)} entries | ranks {scanned + 1}–{scanned + len(items)}")
        result = select(items, now, scanned + 1)
        if result:
            return result
        scanned += len(items)
        token = data.get("nextPageToken")
        if not token or token in seen_tokens or not items:
            break
        seen_tokens.add(token)
        params["pageToken"] = token
    raise RuntimeError(f"No eligible English video <=60s published within 24h in {scanned} US chart entries")
