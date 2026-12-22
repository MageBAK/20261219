"""English category templates and vertical layout settings."""
import json
import re

TEMPLATES = json.loads(r'''{"1":{"name":"Film & Animation","background":"9:16 backlit theater shot of {scene_subject}, dark lower half, no text.","font":"Inter Medium","hook":"none","tag":"","mode":"speaker_word_rapid","color":"#FFD60A"},"2":{"name":"Autos & Vehicles","background":"9:16 rainy night shot of {scene_subject}, dark lower half, no text.","font":"Barlow Condensed ExtraBold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FF3B30"},"10":{"name":"Music","background":"9:16 dim studio shot of {scene_subject}, dark lower half, no text.","font":"JetBrains Mono Bold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FFD60A"},"15":{"name":"Pets & Animals","background":"9:16 warm desk shot of {scene_subject}, shaded lower half, no text.","font":"Space Mono Bold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FFD60A"},"17":{"name":"Sports","background":"9:16 stadium action of {scene_subject}, dark lower half, no text.","font":"Barlow Condensed ExtraBold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FF3B30"},"19":{"name":"Travel & Events","background":"9:16 dusk wide shot of {scene_subject}, dark lower half, no text.","font":"Inter Medium","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FFD60A"},"20":{"name":"Gaming","background":"9:16 dark corridor shot of {scene_subject}, dark lower half, no text.","font":"JetBrains Mono Bold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FFD60A"},"22":{"name":"People & Blogs","background":"9:16 sunlit scene of {scene_subject}, soft dark lower half, no text.","font":"Inter SemiBold","hook":"none","tag":"","mode":"speaker_word_rapid","color":"#34D399"},"23":{"name":"Comedy","background":"9:16 spotlight stage shot of {scene_subject}, dark lower half, no text.","font":"Barlow Condensed ExtraBold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FFD60A"},"24":{"name":"Entertainment","background":"9:16 backstage light shot of {scene_subject}, dark lower half, no text.","font":"Barlow Condensed ExtraBold","hook":"first_2s","tag":"","mode":"speaker_word_rapid","color":"#FF3B30"},"25":{"name":"News & Politics","background":"9:16 moody desk shot of {scene_subject}, shaded lower half, no text.","font":"Inter SemiBold","hook":"persistent","tag":"NEWS","mode":"speaker_word_rapid","color":"#FFD60A"},"26":{"name":"Howto & Style","background":"9:16 clean flat lay of {scene_subject}, shaded lower half, no text.","font":"Inter SemiBold","hook":"persistent","tag":"HOW TO","mode":"speaker_word_rapid","color":"#34D399"},"27":{"name":"Education","background":"9:16 blank slate shot of {scene_subject}, shaded lower half, no text.","font":"Inter SemiBold","hook":"persistent","tag":"LEARN","mode":"speaker_word_rapid","color":"#FFD60A"},"28":{"name":"Science & Technology","background":"9:16 dark PCB macro of {scene_subject}, dark lower half, no text.","font":"JetBrains Mono Medium","hook":"persistent","tag":"TECH","mode":"speaker_word_rapid","color":"#22D3EE"},"29":{"name":"Nonprofits & Activism","background":"9:16 dawn ridge shot of {scene_subject}, dark lower half, no text.","font":"Source Serif 4 SemiBold","hook":"persistent","tag":"IMPACT","mode":"speaker_word_rapid","color":"#FFD60A"}}''')
WIDTH, HEIGHT, FPS = 1080, 1920, 24
ACTIVE_WORD = {
    "center": (540, 1080), "margin": 100, "max_font_size": 96,
    "color": "#FFFFFF", "scale_y": 118, "spacing": -1.5, "outline": 6, "shadow": 3.5,
    "pop_ms": 60, "pop_scale": 1.14, "max_gap_ms": 250,
}
HOOK_Y = round(HEIGHT * 0.16)
SPEAKER_Y = round(HEIGHT * 0.595)
CAPTION_Y = round(HEIGHT * 0.648)
CAPTION_BOUNDS = (108, round(HEIGHT * 0.63), 886, round(HEIGHT * 0.67))
NEGATIVE = "watermark, logo, random gibberish text, extra subtitles, UI overlay"
HOOK_DESIGN = {"action": "yellow_brush", "information": "label_bar",
               "fade_out_start": 1.8, "fade_out_duration": 0.2}
BASE_FONT_SIZE = 80
CAPTION_STYLE = {
    "speaker": {"y_ratio": 0.595, "font_scale": 0.45, "letter_spacing_em": 0.08,
                "color": "#FFFFFFCC", "badge_bg": "#00000088"},
    "word_stream": {"y_ratio": 0.648, "font_scale": 1.18, "default_color": "#FFFFFF",
                    "shadow": "0 4px 16px rgba(0, 0, 0, 0.65)"},
    "bottom_scrim": {"y_start": 0.54, "y_end": 1.0, "opacity_end": 0.55},
}


def style(category):
    return TEMPLATES.get(str(category), TEMPLATES["24"])


def speaker_color(label, spec):
    return CAPTION_STYLE["speaker"]["color"]


def word_font_size(text, face, reference_size=100, uppercase=True):
    """Size the widest spoken word to half the video width using the selected font."""
    words = ["".join(c for c in part if c.isalnum()) for part in str(text or "").split()
             if "://" not in part and not part.lower().startswith("www.")]
    if uppercase:
        words = [word.upper() for word in words]
    width = max((face.getlength(word) for word in words), default=0)
    return max(8, round(WIDTH * 0.5 * reference_size / width)) if width else BASE_FONT_SIZE
