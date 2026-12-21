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


def choose(seen, explicit, search):
    if explicit:
        if not ID.fullmatch(explicit):
            raise ValueError("Invalid video ID")
        if explicit in seen:
            raise ValueError("This video was already selected")
        return explicit
    page = None
    for _ in range(5):
        result = search(page)
        for item in result.get("items", []):
            video_id = (item.get("id") or {}).get("videoId", "")
            if ID.fullmatch(video_id) and video_id not in seen:
                return video_id
        page = result.get("nextPageToken")
        if not page:
            break
    raise RuntimeError("No unused video found in the search results")


def main():
    base, token, seen, sha = history()
    key = os.environ["YOUTUBE_API_KEY"]
    topic = os.environ.get("SHORTS_TOPIC", "").strip() or "Roblox"
    def search(page):
        params = {"part": "snippet", "type": "video", "q": topic, "order": "date",
                  "maxResults": 50, "key": key}
        if page:
            params["pageToken"] = page
        return request("https://www.googleapis.com/youtube/v3/search?" + urlencode(params))
    video_id = choose(seen, os.environ.get("REQUESTED_VIDEO_ID", "").strip(), search)
    seen.append(video_id)
    content = base64.b64encode(json.dumps({"video_ids": seen}, indent=2).encode()).decode()
    body = {"message": "Record selected YouTube video " + video_id, "branch": BRANCH, "content": content}
    if sha:
        body["sha"] = sha
    request(base + "/contents/" + PATH, token=token, method="PUT", body=body)
    with open(os.environ["GITHUB_ENV"], "a", encoding="utf-8") as env:
        env.write("SOURCE_VIDEO_ID=" + video_id + "\n")
    print("Selected new video:", video_id)


if __name__ == "__main__":
    main()
