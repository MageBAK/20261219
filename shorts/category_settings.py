"""Editorial guidance for narration only. Category never chooses an image style."""

CATEGORIES = {
    "1": ("Film & Animation", "story"), "2": ("Autos & Vehicles", "explain"),
    "10": ("Music", "describe"), "15": ("Pets & Animals", "describe"),
    "17": ("Sports", "describe"), "19": ("Travel & Events", "place"),
    "20": ("Gaming", "story"), "22": ("People & Blogs", "describe"),
    "23": ("Comedy", "story"), "24": ("Entertainment", "story"),
    "25": ("News & Politics", "report"), "26": ("Howto & Style", "explain"),
    "27": ("Education", "explain"), "28": ("Science & Technology", "explain"),
    "29": ("Nonprofits & Activism", "explain"), "43": ("Shows", "story"),
    "44": ("Trailers", "describe"),
}

def profile(category_id):
    name, mode = CATEGORIES.get(str(category_id), ("Other", "describe"))
    return {"category_name": name, "narrative_mode": mode}

GUIDANCE = {
    "report": "Lead with the documented development. Attribute the evidence, then explain what is still unknown. No speculation.",
    "explain": "Give the answer, explain how it works with one concrete detail, then its practical meaning. Do not invent causes.",
    "place": "Lead with what distinguishes the location, move from the setting to a specific feature, then explain why it matters.",
    "story": "Lead with the revealed outcome, then the source-backed stakes and one revealing detail. Never invent a twist or ending.",
    "describe": "Open with the main observation, show a specific difference, then explain why that difference matters.",
}


def editorial_direction(category_id):
    settings = profile(category_id)
    return GUIDANCE[settings["narrative_mode"]]
