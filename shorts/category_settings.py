"""Shared YouTube category settings for story and thumbnail planning."""

CATEGORIES = {
    "1": ("Film & Animation", "story"), "2": ("Autos & Vehicles", "explain"),
    "10": ("Music", "describe"), "15": ("Pets & Animals", "describe"),
    "17": ("Sports", "describe"), "19": ("Travel & Events", "describe"),
    "20": ("Gaming", "story"), "22": ("People & Blogs", "describe"),
    "23": ("Comedy", "story"), "24": ("Entertainment", "story"),
    "25": ("News & Politics", "explain"), "26": ("Howto & Style", "explain"),
    "27": ("Education", "explain"), "28": ("Science & Technology", "explain"),
    "29": ("Nonprofits & Activism", "explain"), "43": ("Shows", "story"),
    "44": ("Trailers", "describe"),
}

def profile(category_id):
    name, mode = CATEGORIES.get(str(category_id), ("Other", "describe"))
    return {"category_name": name, "narrative_mode": mode}

GUIDANCE = {
    "story": "Create an original fictional story. Build a clear conflict and payoff.",
    "describe": "Describe the concrete subject and why it is interesting. Use an engaging progression grounded in the supplied seed.",
    "explain": "Explain the supplied topic clearly and engagingly. Separate speculation from facts. Do not invent claims, events, dates, or instructions.",
}
