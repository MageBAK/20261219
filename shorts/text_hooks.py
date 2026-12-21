"""Shared checks for short audience signals and public-facing hooks."""
import re

PROFANITY = re.compile(r"\b(?:wtf|w\s*[.]?\s*t\s*[.]?\s*f|shit|shitty|hell|fuck|fucking|fucked|fck|stfu|bitch|bullshit)\b", re.I)
REACTIONS = {"wow", "lol", "lmao", "lmfao", "bruh", "nice", "cool", "omg", "wtf",
             "wth", "what", "yes", "no", "hi", "hello", "hey", "ok", "okay", "fr"}

def useful_signal(value):
    words = re.findall(r"[^\W_]+(?:'[^\W_]+)?", str(value or ""), re.UNICODE)
    return len(words) >= 3 and sum(w.casefold() not in REACTIONS for w in words) >= 2

def has_profanity(value):
    return bool(PROFANITY.search(str(value or "")))
