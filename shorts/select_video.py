"""Select a previously unused YouTube video and persist selection on a history branch."""
import base64
import json
import os
import re
from urllib.error import HTTPError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BRANCH = "video-history"
PATH = ".video-history/seen.json"
SEED = ["w4WHK5tYjB0"]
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


def history():
    repo = os.environ["GITHUB_REPOSITORY"]
    token = os.environ["GITHUB_TOKEN"]
    base = os.environ.get("GITHUB_API_URL", "https://api.github.com") + "/repos/" + repo
    try:
        request(base + "/git/ref/heads/" + BRANCH, token=token)
    except RuntimeError as exc:
        if str(exc) != "HTTP 404":
            raise
        request(base + "/git/refs", token=token, method="POST",
                body={"ref": "refs/heads/" + BRANCH, "sha": os.environ["GITHUB_SHA"]})
    try:
        file = request(base + "/contents/" + PATH + "?" + urlencode({"ref": BRANCH}), token=token)
        seen = json.loads(base64.b64decode(file["content"]))["video_ids"]
        sha = file["sha"]
    except RuntimeError as exc:
        if str(exc) != "HTTP 404":
            raise
        seen, sha = [], None
    return base, token, list(dict.fromkeys(SEED + seen)), sha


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


def choose(now, chart, seen):
    """Choose the first eligible video in YouTube's chart order."""
    page = None
    rank = 0
    for _ in range(4):
        result = chart(page)
        for item in result.get("items", []):
            rank += 1
            video_id = item.get("id", "")
            if ID.fullmatch(video_id) and video_id not in seen and eligible(item, now):
                return video_id, rank
        page = result.get("nextPageToken")
        if not page:
            break
    raise RuntimeError("No unused eligible video in the recent US mostPopular chart")


def main():
    from datetime import datetime, timezone
    base, token, seen, sha = history()
    key = os.environ["YOUTUBE_API_KEY"]
    def chart(page):
        params = {"part": "snippet,contentDetails,statistics,liveStreamingDetails",
                  "chart": "mostPopular", "regionCode": "US", "maxResults": 50, "key": key}
        if page:
            params["pageToken"] = page
        return request("https://www.googleapis.com/youtube/v3/videos?" + urlencode(params))
    video_id, rank = choose(datetime.now(timezone.utc), chart, set(seen))
    if video_id not in seen:
        seen.append(video_id)
    content = base64.b64encode(json.dumps({"video_ids": seen}, indent=2).encode()).decode()
    body = {"message": "Record selected YouTube video " + video_id, "branch": BRANCH, "content": content}
    if sha:
        body["sha"] = sha
    request(base + "/contents/" + PATH, token=token, method="PUT", body=body)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        env.write("SOURCE_VIDEO_ID=" + video_id + "\n")
    print("Selected video:", video_id, "| US mostPopular rank:", rank, "| age <= 24h")


if __name__ == "__main__":
    main()
