"""Use the same independent observations for single-thumbnail and video work."""
from .four_shots import profiles, visual_identifiers


def source_visual(image, source):
    """Source metadata may only suppress names, never supply visual features."""
    if image is None:
        return {}
    from .creative_story import describe
    observations = describe([("original", image)])
    visuals, _ = profiles(observations, visual_identifiers(source.get("snippet") or source))
    return visuals.get("original", {})


def style_cue(image, source):
    """Compatibility adapter for callers expecting a short style phrase."""
    visual = source_visual(image, source)
    keys = ("art_medium", "rendering_style", "geometry_style", "materials", "lighting")
    return ", ".join(visual[k] for k in keys if visual.get(k))
