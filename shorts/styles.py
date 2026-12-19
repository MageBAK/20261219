"""Photographic styling by YouTube category."""
STYLES = {
    "1": "cinematic side profile, soft window light, natural film grain",
    "2": "night street, dark asphalt, white storefront light, red brake lights",
    "10": "extreme close-up of a microphone or analog lens, direct flash, 16mm grain",
    "15": "low angle, tactile fur, warm lamp light, subtle film grain",
    "17": "stadium floodlights, green turf, red accent, decisive officiating prop",
    "19": "evening alley or festival, warm lantern glow, architectural framing",
    "20": "thriller hallway, slightly open doorway, deep shadows, yellow or red light",
    "22": "candid living room, close-up of everyday props, home movie grain",
    "23": "deadpan studio still, bold three-color palette, absurd misplaced prop",
    "24": "wide theatrical still, quiet ironic aftermath, clean composition",
    "25": "editorial flat lay, neutral gray backdrop, civic props",
    "26": "overhead flat lay, off-white backdrop, tools, softbox light",
    "27": "tabletop catalog composition, distinct demonstration objects, sharp macro detail",
    "28": "macro circuit board, optical glass or mechanical switch, directional bench light",
    "29": "quiet documentary style, muted daylight, uncluttered natural composition",
}


def style(category):
    return STYLES.get(str(category), "clean photographic composition, natural lighting")
