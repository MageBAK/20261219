"""Select an interesting video from the current YouTube mostPopular chart."""
import json
import os
import re
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

ID = re.compile(r"^[A-Za-z0-9_-]{11}$")


def request(url, *, token=None, method="GET", body=None):
    headers = {"User-Agent": "shorts-video-selector", "Accept": "application/json"}
    if token:
        headers["Authorization"] = "Bearer " + token
    if body is not None:
        headers["Content-Type"] = "application/json"
    req = Request(url, data=json.dumps(body).encode() if body is not None else None,
                  headers=headers, method=method)
    try:
        with urlopen(req, timeout=45) as response:
            return json.load(response)
    except HTTPError as exc:
        # Never expose URLs, which may contain a YouTube API key.
        raise RuntimeError(f"HTTP {exc.code}") from None


def eligible(item, now):
    from datetime import datetime
    from .collect import duration_seconds, english
    try:
        snippet = item["snippet"]
        published = datetime.fromisoformat(snippet["publishedAt"].replace("Z", "+00:00"))
        age_hours = (now - published).total_seconds() / 3600
        duration = duration_seconds(item["contentDetails"]["duration"])
        return (0 <= age_hours <= 24 and 0 < duration <= 60 and english(snippet)
                and snippet.get("liveBroadcastContent", "none") == "none"
                and not item.get("liveStreamingDetails"))
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return False


def choose(now, chart, comment_sample):
    """Rank current eligible chart entries and inspect comments on the shortlist."""
    import math
    candidates, page, rank = [], None, 0
    for _ in range(4):
        result = chart(page)
        for item in result.get("items", []):
            rank += 1
            video_id = item.get("id", "")
            if not ID.fullmatch(video_id) or not eligible(item, now):
                continue
            stats = item.get("statistics") or {}
            try:
                views = max(0, int(stats.get("viewCount", 0)))
                comments = max(0, int(stats.get("commentCount", 0)))
                published = __import__("datetime").datetime.fromisoformat(
                    item["snippet"]["publishedAt"].replace("Z", "+00:00"))
                hours = max(1, (now - published).total_seconds() / 3600)
            except (ValueError, TypeError, KeyError):
                continue
            base_score = math.log1p(views / hours) + 0.7 * math.log1p(comments)
            candidates.append((base_score, rank, video_id))
        page = result.get("nextPageToken")
        if not page:
            break
    if not candidates:
        raise RuntimeError("No eligible video in the recent US mostPopular chart")
    scored = []
    for base_score, rank, video_id in sorted(candidates, reverse=True)[:5]:
        try:
            sample = comment_sample(video_id)
        except RuntimeError:
            sample = []
        texts = [str((t.get("snippet") or {}).get("textDisplay") or "") for t in sample]
        questions = sum("?" in text for text in texts)
        specific = sum(len(text.split()) >= 6 for text in texts)
        score = base_score + 0.4 * math.log1p(questions) + 0.3 * math.log1p(specific)
        scored.append((score, -rank, video_id, len(texts), questions))
    score, negative_rank, video_id, count, questions = max(scored)
    print("Selection evidence | score:", round(score, 2), "| sampled comments:", count,
          "| questions:", questions, "| eligible candidates:", len(candidates))
    return video_id, -negative_rank


def main():
    from datetime import datetime, timezone
    key = os.environ["YOUTUBE_API_KEY"]
    def chart(page):
        params = {"part": "snippet,contentDetails,statistics,liveStreamingDetails",
                  "chart": "mostPopular", "regionCode": "US", "maxResults": 50, "key": key}
        if page:
            params["pageToken"] = page
        return request("https://www.googleapis.com/youtube/v3/videos?" + urlencode(params))
    def comment_sample(video_id):
        params = {"part": "snippet", "videoId": video_id, "maxResults": 20,
                  "order": "relevance", "textFormat": "plainText", "key": key}
        return request("https://www.googleapis.com/youtube/v3/commentThreads?" +
                       urlencode(params)).get("items", [])
    video_id, rank = choose(datetime.now(timezone.utc), chart, comment_sample)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        env.write("SOURCE_VIDEO_ID=" + video_id + "\n")
    print("Selected video:", video_id, "| US mostPopular rank:", rank, "| age <= 24h")


if __name__ == "__main__":
    main()
