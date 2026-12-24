"""Render category-specific graphics and centered Ken Burns clips."""
from contextlib import nullcontext
from functools import lru_cache
import json
import math
import os
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageFilter

from . import overlays
from .fonts import FONT_DIR, font_path
from .progress import log, activity, audit
from .music import create_bed
from .musicgen import generate_music
from .effects import create_effects
from .styles import (ACTIVE_WORD, WIDTH, HEIGHT, FPS, HOOK_Y, CAPTION_Y, CAPTION_BOUNDS,
                     SPEAKER_Y, BASE_FONT_SIZE, CAPTION_STYLE, HOOK_DESIGN, speaker_color, style, word_font_size)
from .timing import prepare_speech, word_times, merge_functions, normalized, scene_segments, scene_frame_counts


def run(*args):
    try:
        with (activity("Final video encoding") if "-movflags" in args else nullcontext()):
            subprocess.run([str(arg) for arg in args], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{Path(str(args[0])).name} failed (exit {exc.returncode}); see stderr above") from exc


@lru_cache(maxsize=96)
def category_font(category, size):
    return ImageFont.truetype(str(font_path(style(category)["font"])), size)


def fit_font(text, category, size, width, height):
    while size >= 8:
        font = category_font(category, size)
        l, t, r, b = font.getbbox(text)
        if r-l <= width and b-t <= height:
            return font, size
        size -= 2
    raise ValueError("Text cannot fit within layout bounds")


def hook_banner(text, path, category, fixed=False):
    spec = style(category)
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    y = HOOK_Y
    if fixed or spec["hook"] == "first_2s":
        text = text.upper()
        font, _ = fit_font(text, category, 76, 850, 82)
        width = draw.textlength(text, font=font)
        left, right = round(WIDTH/2-width/2-22), round(WIDTH/2+width/2+22)
        # Brush edges remain inside the hook safe area.
        edges = [(left+8,y-32),(right-5,y-32),(right,y-24),(right-8,y-12),
                 (right-2,y-3),(right-12,y+10),(right-5,y+20),(right-15,y+32),
                 (left-8,y+32),(left+1,y+22),(left-5,y+12),(left+5,y-2),(left-2,y-14)]
        draw.polygon([(px, round(y + (py-y)*1.55)) for px, py in edges], fill="#FFD60A")
        x = WIDTH/2-width/2
        words = text.split()
        for i, word in enumerate(words):
            draw.text((x,y), word, font=font, anchor="lm",
                      fill="#FF3B30" if i == len(words)-1 else "#101010")
            x += draw.textlength(word+" ", font=font)
    elif spec["hook"] == "persistent":
        label = spec["tag"]
        text = text.upper()
        font, _ = fit_font(label + " | " + text, category, 60, 880, 64)
        lw = draw.textlength(label, font=font) + 30
        tw = draw.textlength(text, font=font) + 30
        left = (WIDTH-lw-tw)/2
        right = left+lw+tw
        draw.rounded_rectangle((left,y-44,right,y+44), radius=9, fill="#FFFFFF")
        draw.rounded_rectangle((left,y-44,left+lw,y+44), radius=9, fill="#FF3B30")
        draw.text((left+lw/2,y), label, font=font, anchor="mm", fill="#FFFFFF")
        draw.text((left+lw+tw/2,y), text, font=font, anchor="mm", fill="#101010")
    canvas.save(path)


def ass_time(seconds):
    centis = round(seconds * 100)
    return f"{centis//360000}:{centis//6000%60:02d}:{centis//100%60:02d}.{centis%100:02d}"


def ass_color(hex_color):
    h = hex_color.lstrip("#")
    return "&H" + h[4:6] + h[2:4] + h[0:2] + "&"


def speaker_label(plan, category):
    label = (plan or {}).get("speaker_label", "")
    if isinstance(label, str) and re.fullmatch(r"[A-Z]+(?: [A-Z]+)?", label) and len(label) <= 24:
        return label
    return "COMMENTATOR" if str(category) == "17" else "HOST"


def backplate(path, plan, category):
    spec = style(category)
    label = speaker_label(plan, category)
    settings = CAPTION_STYLE["speaker"]
    scrim = CAPTION_STYLE["bottom_scrim"]
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    start, end = scrim["y_start"], scrim["y_end"]
    for y in range(round(HEIGHT*start), HEIGHT):
        opacity = min(1, max(0, (y/HEIGHT-start)/(end-start))) * scrim["opacity_end"]
        draw.line((0, y, WIDTH, y), fill=(0, 0, 0, round(255*opacity)))
    if plan.get("fit_speech"):
        canvas.save(path)
        return None
    badge = Image.new("RGBA", (WIDTH, HEIGHT))
    bd = ImageDraw.Draw(badge)
    font, size = fit_font(label, category, round(BASE_FONT_SIZE*settings["font_scale"]), 600, 50)
    spacing = size * settings["letter_spacing_em"]
    widths = [font.getlength(c) for c in label]
    width = sum(widths) + max(0, len(label)-1)*spacing
    x = 497-width/2
    bd.rounded_rectangle((x-14, SPEAKER_Y-size*.75-5, x+width+14, SPEAKER_Y+size*.75+5),
                         radius=12, fill=settings["badge_bg"])
    lettering = Image.new("RGBA", (WIDTH, HEIGHT))
    ld = ImageDraw.Draw(lettering)
    for char, advance in zip(label, widths):
        ld.text((x, SPEAKER_Y), char, font=font, anchor="lm", fill=settings["color"])
        x += advance + spacing
    canvas = Image.alpha_composite(canvas, badge)
    Image.alpha_composite(canvas, lettering).save(path)
    return label


def make_stream(words, duration, category, plan=None):
    """Display exactly one spoken word per event, without punctuation."""
    rapid = style(category)["mode"] == "speaker_word_rapid"
    nouns = {normalized(w) for w in (plan or {}).get("highlight_words", []) if isinstance(w, str)}
    stream = []
    for word in words:
        if "://" in str(word["text"]) or str(word["text"]).lower().startswith("www."):
            continue
        text = "".join(c for c in str(word["text"]) if c.isalnum())
        start = max(0, min(duration, word["start"]))
        end = max(0, min(duration, word["end"]))
        if not text or end <= start:
            continue
        stream.append({"text": text.upper() if rapid else text, "start": start, "end": end,
                       "highlight": normalized(text) in nouns})
    return stream


def captions(narration, path, category=24, plan=None, words=None, duration=60):
    spec = style(category)
    rapid = spec["mode"] == "speaker_word_rapid"
    if words is None:
        words = word_times(narration, [], duration)
    stream = make_stream(words, duration, category, plan)
    font = category_font(category, BASE_FONT_SIZE).getname()[0]
    caption_size = word_font_size(narration, category_font(category, 100), uppercase=rapid)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},48,&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,0,0,5,108,194,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    nouns = {normalized(w) for w in (plan or {}).get("highlight_words", []) if isinstance(w, str)}
    events = []
    for token in stream:
        text = token["text"].replace("\\", "").replace("{", "").replace("}", "")
        _, size = fit_font(text, category, caption_size, 900, 300)
        parts = text.split()
        if rapid and spec["color"]:
            parts = [r"{\c" + ass_color(spec["color"]) + "}" + w + r"{\c&HFFFFFF&}"
                     if normalized(w) in nouns else w for w in parts]
        transition = (r"\fscx112\fscy112\t(0,90,\fscx100\fscy100)" if rapid else r"\fad(140,140)")
        tags = r"{\q2\fs" + str(size) + r"\pos(497," + str(CAPTION_Y) + ")" + transition + "}"
        # Separate shadow layer keeps the lettering sharp. ASS blur 8 approximates
        # a 16px CSS blur radius at the 1080x1920 script resolution.
        shadow_tags = (r"{\q2\fs" + str(size) + r"\pos(497," + str(CAPTION_Y+4) +
                       r")\bord0\shad0\blur8\1c&H000000&\1a&H59&" + transition + "}")
        timing = f"{ass_time(token['start'])},{ass_time(token['end'])}"
        events.append(f"Dialogue: 0,{timing},Default,,0,0,0,,{shadow_tags}{text}\n")
        events.append(f"Dialogue: 1,{timing},Default,,0,0,0,,{tags}{' '.join(parts)}\n")
    path.write_text(header + "".join(events), encoding="utf-8")
    return stream


CAPTION_CENTER = (510, round(HEIGHT * 0.755))
ACCENT = "#FFDE58"

# Category-specific chrome horizon-reflection palettes.
CHROME_PRESETS = {
    "silver_chrome": {
        "name": "silver_chrome_reflection",
        "stops": [
            (0.00, (255, 255, 255)), (0.24, (208, 218, 232)),
            (0.47, (255, 255, 255)), (0.52, (34, 42, 54)),
            (0.76, (132, 148, 170)), (1.00, (236, 243, 252)),
        ],
    },
    "cyber_blue_chrome": {
        "name": "cyber_blue_chrome_reflection",
        "stops": [
            (0.00, (255, 255, 255)), (0.24, (145, 225, 255)),
            (0.47, (240, 252, 255)), (0.52, (12, 36, 78)),
            (0.76, (58, 152, 235)), (1.00, (205, 240, 255)),
        ],
    },
    "gold_chrome": {
        "name": "gold_chrome_reflection",
        "stops": [
            (0.00, (255, 253, 235)), (0.24, (255, 224, 115)),
            (0.47, (255, 250, 210)), (0.52, (74, 44, 10)),
            (0.76, (212, 158, 42)), (1.00, (255, 238, 165)),
        ],
    },
    "crimson_chrome": {
        "name": "crimson_chrome_reflection",
        "stops": [
            (0.00, (255, 245, 245)), (0.24, (255, 150, 160)),
            (0.47, (255, 235, 238)), (0.52, (68, 12, 22)),
            (0.76, (215, 58, 75)), (1.00, (255, 195, 205)),
        ],
    },
}

CATEGORY_CHROME_MAP = {
    "20": "cyber_blue_chrome",
    "28": "cyber_blue_chrome",
    "17": "gold_chrome",
    "10": "gold_chrome",
    "2": "gold_chrome",
    "22": "crimson_chrome",
    "24": "silver_chrome",
    "25": "silver_chrome",
}


def get_chrome_preset(category):
    return CHROME_PRESETS[CATEGORY_CHROME_MAP.get(str(category), "silver_chrome")]


def active_captions(path, words, segments, frame_count, category=24):
    """Render large Anton words with a reliable clipped white-to-steel ASS gradient."""
    from .overlays import face

    spec = ACTIVE_WORD
    font = face(136)
    family = font.getname()[0]
    cx, cy = spec["center"]
    scale_y, outline, spacing = spec["scale_y"], spec["outline"], spec["spacing"]
    pop = spec["pop_scale"]
    transition = (rf"\fscx{100*pop:g}\fscy{scale_y*pop:g}"
                  rf"\t(0,{spec['pop_ms']},\fscx100\fscy{scale_y})")
    width = WIDTH - 2 * (spec["margin"] + outline + 10)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
ScaledBorderAndShadow: yes
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Word,{family},136,&H00FFFFFF,&H0090857C,&H00000000,&H80000000,-1,0,0,0,100,{scale_y},{spacing},0,1,{outline},{spec['shadow']},5,100,100,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

    def clock(frame):
        return ass_time((frame * 100 // FPS) / 100)

    tokens = []
    for word in words:
        if word["start"] >= frame_count / FPS or word["end"] <= 0:
            continue
        clean = re.sub(r"\{\\[^}]*\}|[\\{}]", "", word["text"])
        parts = [part.strip('.,!?;:"“”()[]…') for part in clean.split()]
        parts = [part for part in parts if any(c.isalnum() for c in part)]
        for i, part in enumerate(parts):
            token = dict(word, display_text=part.upper())
            if len(parts) > 1:
                step = (word["end"] - word["start"]) / len(parts)
                token.update(text=part, start=word["start"] + step*i, end=word["start"] + step*(i+1))
            tokens.append(token)

    LEAD_OFFSET_SEC = 0.08
    tokens = tokens[:frame_count]
    starts = []
    for i, token in enumerate(tokens):
        earliest = starts[-1] + 1 if starts else 0
        latest = frame_count - len(tokens) + i
        lead_start = max(0.0, token["start"] - LEAD_OFFSET_SEC)
        starts.append(max(earliest, min(round(lead_start * FPS), latest)))

    # libass does not reliably implement \1vc. Adjacent clipped ASS color bands
    # provide the same vertical gradient using supported clip and primary-color tags.
    bands = 16
    events = []
    chrome_stops = get_chrome_preset(category)["stops"]

    def sample_chrome_rgb(pos):
        for (p0, c0), (p1, c1) in zip(chrome_stops, chrome_stops[1:]):
            if p0 <= pos <= p1:
                ratio = (pos - p0) / max(1e-6, p1 - p0)
                return tuple(round(c0[k] + (c1[k] - c0[k]) * ratio)
                             for k in range(3))
        return chrome_stops[-1][1]

    for i, token in enumerate(tokens):
        start = starts[i]
        end = min(frame_count, max(start + 1, math.ceil(token["end"] * FPS)))
        if i + 1 < len(tokens):
            if tokens[i+1]["start"] <= token["end"] + spec["max_gap_ms"] / 1000:
                end = starts[i+1]
            else:
                end = min(end, starts[i+1])
        text = token["display_text"]
        advance = max(font.getlength(text), sum(font.getlength(ch) for ch in text))
        cap = 136 if len(text) <= 9 else 118
        size = min(cap, max(1, math.floor(
            font.size * width / (pop * max(1, advance)))))
        glyph_height = max(1, round(size * 1.18))
        top = round(cy - glyph_height / 2)
        timing = f"{clock(start)},{clock(end)}"
        base_tags = (rf"\an5\pos({cx},{cy})\fs{size}\1c&HFFFFFF&"
                     + rf"\bord{outline}\shad{spec['shadow']}" + transition)
        events.append(f"Dialogue: 0,{timing},Word,,0,0,0,,"
                      + "{" + base_tags + "}" + text + "\n")
        for band in range(bands):
            ratio = (band + 0.5) / bands
            rgb = sample_chrome_rgb(ratio)
            color = ass_color("#{0:02X}{1:02X}{2:02X}".format(*rgb))
            y1 = top + (glyph_height * band // bands)
            y2 = top + (glyph_height * (band + 1) // bands)
            tags = (rf"\an5\pos({cx},{cy})\fs{size}\bord0\shad0"
                    + rf"\clip(0,{y1},{WIDTH},{y2})\1c{color}" + transition)
            events.append(f"Dialogue: 1,{timing},Word,,0,0,0,,"
                          + "{" + tags + "}" + text + "\n")
        token.update(start_frame=start, end_frame=end, center=[cx, cy], font_size=size,
                     gradient=get_chrome_preset(category)["name"], gradient_bands=bands)
    path.write_text(header + "".join(events), encoding="utf-8")
    return tokens

def phrase_captions(path, words, segments):
    from .timing import caption_groups
    stream = caption_groups(words, segments)
    font = ImageFont.truetype("DejaVuSans-Bold.ttf", 100)
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: {WIDTH}
PlayResY: {HEIGHT}
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Phrase,{font.getname()[0]},94,&H00FFFFFF,&H00FFFFFF,&H00100D0B,&H80000000,-1,0,0,0,100,100,0,0,1,6,4,5,36,36,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for block in stream:
        parts = re.sub(r"[\\{}]", "", block["text"]).split()
        size = min(108, int(95500 / max(font.getlength(" ".join(parts)), 1)))
        loud = max(range(len(parts)), key=lambda i: (any(c.isdigit() for c in parts[i]), len(normalized(parts[i]))))
        parts[loud] = r"{\c" + ass_color(ACCENT) + "}" + parts[loud] + r"{\c&HFFFFFF&}"
        x, y = CAPTION_CENTER
        tags = rf"{{\an5\pos({x},{y})\fs{size}\fad(35,35)}}"
        times = f"{ass_time(block['start'])},{ass_time(block['end'])}"
        events.append(f"Dialogue: 0,{times},Phrase,,0,0,0,,{tags}{' '.join(parts)}\n")
    path.write_text(header + "".join(events), encoding="utf-8")
    return stream


def opening_banner(plan, path):
    """Use the two clean thumbnail lines as a brief, compact opening title."""
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    rows = plan.get("hook_lines") or [plan["top_hook"]]
    for i, line in enumerate(rows):
        face = ImageFont.truetype("DejaVuSans-Bold.ttf", 100)
        face = face.font_variant(size=min(96 if i == 0 else 80,
                                         int(83500 / max(1, face.getlength(line)))))
        xy = (WIDTH // 2, 225 + i * 105)
        if i:
            l, t, r, b = draw.textbbox(xy, line, font=face, anchor="mm")
            draw.rounded_rectangle((l-28, t-17, r+28, b+19), 14, "#B41621", "#FFFFFF", 4)
        draw.text(xy, line, font=face, anchor="mm", fill="white" if i else ACCENT,
                  stroke_width=2 if i else 8, stroke_fill="#771018" if i else "#14121A")
    canvas.save(path)


# Initial and final crop magnifications, horizontal and vertical focal positions.
MOVES = (
    ("push in", 1.00, 1.13, .5, .5, .5, .37),
    ("track right", 1.12, 1.12, .05, .95, .5, .5),
    ("reveal", 1.15, 1.00, .5, .5, .36, .5),
    ("tilt down", 1.12, 1.12, .5, .5, .08, .92),
    ("track left", 1.12, 1.09, .96, .04, .42, .42),
    ("settle", 1.0, 1.065, .5, .5, .5, .44),
)


def camera(i, frame_count):
    _, z0, z1, x0, x1, y0, y1 = MOVES[i % len(MOVES)]
    ease = f"(0.5-0.5*cos(PI*on/{max(1, frame_count-1)}))"
    return (f"{z0}+({z1-z0})*{ease}",
            f"(iw-iw/zoom)*({x0}+({x1-x0})*{ease})",
            f"(ih-ih/zoom)*({y0}+({y1-y0})*{ease})")


def render(narration, plan, images, output, category=24):
    spec = style(category)
    images, output = Path(images).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        hook = tmp / "hook.png"
        hook_text = plan["top_hook"].upper()
        fixed_hook = bool(hook_text) and not plan.get("fit_speech")
        if spec["mode"] == "speaker_word_rapid":
            hook_text = hook_text.upper()
        creative = plan.get("fit_speech", False)
        if creative and len(plan.get("scenes") or []) != 6:
            raise RuntimeError("Creative render requires exactly six scene images")
        if creative:
            # Carry the thumbnail title into the video as a compact top banner.
            opening_banner(plan, hook)
        else:
            hook_banner(hook_text, hook, category, fixed=fixed_hook)
        plate = tmp / "backplate.png"
        label = backplate(plate, plan, category)
        wav, words, speech_duration = prepare_speech(narration, output, category, target_seconds=plan.get('narration_target_seconds'), playback_speed=plan.get('narration_playback_speed', 1.0))
        if creative:
            font_name = overlays.prepare_type()
            words, timing_source = overlays.aligned_words(words, speech_duration)
            from .progress import artifact_read
            if timing_source == "tts":
                timing_source = artifact_read("speech_timing.json", {}).get("timing_source", "tts")
        body_frames = max((3 if creative else 30) * FPS, math.ceil(speech_duration * FPS))
        body_duration = body_frames / FPS
        outro_frames = round(plan.get("outro_seconds", 0) * FPS) if creative else 0
        total_frames = body_frames + outro_frames
        duration = total_frames / FPS
        log(f"AUDIO | {speech_duration:.2f}s speech | {len(words)} words | video={duration:.2f}s")
        fitted = tmp / "fitted.wav"
        run("ffmpeg", "-y", "-loglevel", "error", "-i", wav,
            "-af", f"apad,atrim=duration={duration:.6f}", fitted)
        segments = plan.get("directed_segments") or scene_segments(narration, count=len(plan.get("scenes") or []) or 6)
        frame_counts = scene_frame_counts(narration, words, speech_duration, FPS,
                                          total_seconds=body_duration, segments=segments)
        clock_story = creative and plan.get("clock_reversal", False)
        watch_pov = creative and plan.get("watch_pov")
        if watch_pov:
            from .watch import watch_layers, speed as hand_speed
            phase = 0
            watch_rate = 0.65
        clips = []
        three_cut_image = None
        if creative:
            # Preserve each generated source cut in a three-panel vertical stack.
            three_cut_image = tmp / "three_cuts.png"
            panel_height = HEIGHT // 3
            stacked = Image.new("RGB", (WIDTH, HEIGHT), (8, 10, 16))
            for panel_index, source_index in enumerate((2, 3, 4)):
                with Image.open(images / f"{source_index:02d}.png") as source_image:
                    source = source_image.convert("RGB")
                    tile = ImageOps.fit(source, (WIDTH, panel_height)).filter(ImageFilter.GaussianBlur(28)).convert("RGBA")
                    shade = Image.new("RGBA", tile.size, (0, 0, 0, 105))
                    tile = Image.alpha_composite(tile, shade)
                    foreground = ImageOps.contain(source, (WIDTH // 3, panel_height))
                    tile.alpha_composite(foreground.convert("RGBA"),
                                         ((WIDTH - foreground.width) // 2, 0))
                    draw = ImageDraw.Draw(tile)
                    draw.rectangle((WIDTH // 3 - 2, 0, 2 * WIDTH // 3 + 2, panel_height - 1),
                                   outline=(245, 245, 245, 210), width=3)
                    stacked.paste(tile.convert("RGB"), (0, panel_index * panel_height))
            stacked.save(three_cut_image)
        for i, speech_frames in enumerate(frame_counts):
            tail = outro_frames if i == len(frame_counts) - 1 else 0
            frame_count = speech_frames + tail
            log(f"VIDEO | scene {i+1}/{len(frame_counts)} | {frame_count/FPS:.2f}s | pan and zoom")
            clip = tmp / f"clip{i}.mp4"
            # Continue the same gentle camera movement through the end card.
            z, x, y = camera(-1 if tail else i, frame_count)
            if creative and i in (1, 2, 3):
                # Keep all three stacked panels fully visible during the explanation.
                z, x, y = "1.0", "(iw-iw/zoom)*0.5", "(ih-ih/zoom)*0.5"
            hook_enable = "1" if fixed_hook or spec["hook"] == "persistent" else ("lt(t,2)" if spec["hook"] == "first_2s" and i == 0 else "0")
            hook_filter = "null"
            if not creative and not fixed_hook and spec["hook"] == "first_2s" and i == 0:
                hook_filter = (f"format=rgba,fade=t=out:st={HOOK_DESIGN['fade_out_start']}:"
                               f"d={HOOK_DESIGN['fade_out_duration']}:alpha=1")
            filters = (f"[0:v]scale=2160:3840:flags=lanczos,format=yuv444p,zoompan=z='{z}':x='{x}':y='{y}':"
                       f"d={frame_count}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1[base];")
            incoming = []
            base_label = "[base]"
            if i + 1 < len(frame_counts) and frame_count > 2 and i in (1, 4):
                # Dissolve within the current scene so the speech timeline stays unchanged.
                fade_frames = min(round(0.22 * FPS), max(1, frame_count // 3))
                fade_duration = fade_frames / FPS
                fade_start = (frame_count - fade_frames) / FPS
                next_zoom = MOVES[i+1][1]
                next_w = round(WIDTH * next_zoom / 2) * 2
                next_h = round(HEIGHT * next_zoom / 2) * 2
                incoming = ["-loop", "1", "-framerate", str(FPS), "-i", images / f"{i+2:02d}.png"]
                filters += (f"[3:v]scale={next_w}:{next_h}:flags=lanczos,crop={WIDTH}:{HEIGHT},format=rgba,"
                            f"fade=t=in:st={fade_start:.6f}:d={fade_duration:.6f}:alpha=1[next];"
                            f"{base_label}[next]overlay=eof_action=repeat[blend];")
                base_label = "[blend]"
            if watch_pov:
                size = (500, 310, 310, 340, 340, 420)[i]
                case, hand = watch_layers(size)
                rim, needle = tmp / "case.png", tmp / "needle.png"
                case.save(rim)
                hand.save(needle)
                watch_rate = hand_speed(segments[i]["text"], watch_rate)
                speed = watch_rate
                x, y = (WIDTH-size)//2, 1000-size//2
                if i not in (0, 5):
                    x, y = 75, 960
                filters += (f"movie='{rim}',format=rgba[case];"
                            f"movie='{needle}',format=rgba,loop=loop=-1:size=1:start=0,"
                            f"setpts=N/({FPS}*TB),rotate=angle='{phase}+({speed})*t':c=none[arm];"
                            f"{base_label}[case]overlay=x={x}:y={y}:eof_action=repeat[body];"
                            f"[body][arm]overlay=x={x}:y={y}:shortest=1[timed];")
                phase += speed * frame_count / FPS
                base_label = "[timed]"
            elif clock_story and i in (0, 2, 3, 4):
                dial = Image.new("RGBA", (144, 144))
                pen = ImageDraw.Draw(dial)
                pen.ellipse((6, 6, 138, 138), fill=(22, 12, 24, 210), outline="#ff5349", width=6)
                pen.line((72, 72, 72, 19), fill="white", width=7)
                pen.ellipse((64, 64, 80, 80), fill="#ffbd48")
                icon = tmp / "clock.png"
                dial.save(icon)
                phase = 2 * frame_counts[2] / FPS if i in (3, 4) else 0
                speed = {0: 1, 2: 2, 3: 0, 4: -2}[i]
                filters += (f"movie='{icon}',format=rgba,loop=loop=-1:size=1:start=0,"
                            f"setpts=N/({FPS}*TB),rotate=angle='{phase}+{speed}*t':c=none[watch];"
                            f"{base_label}[watch]overlay=x=64:y=540:shortest=1[timed];")
                base_label = "[timed]"
            visible = f":enable='lt(n,{speech_frames})'" if tail else ""
            filters += f"{base_label}[1:v]overlay=eof_action=repeat{visible}[plate];"
            if creative:
                # The thumbnail title is composited as a compact persistent top banner.
                if tail:
                    badge = overlays.outro_sequence(tmp / "outro", speech_frames, tail)
                    incoming = ["-framerate", str(FPS), "-i", badge]
                    filters += "[plate]format=rgba[content];[content][3:v]overlay=shortest=1[cta];[cta][2:v]overlay=eof_action=repeat,format=yuv420p[out]"
                else:
                    filters += "[plate][2:v]overlay=eof_action=repeat,format=yuv420p[out]"
            else:
                filters += (f"[2:v]{hook_filter}[hook_layer];"
                            f"[plate][hook_layer]overlay=eof_action=repeat:enable='{hook_enable}',format=yuv420p[out]")
            scene_image = three_cut_image if creative and i in (1, 2, 3) else images / f"{i+1:02d}.png"
            try:
                run("ffmpeg", "-y", "-loglevel", "error", "-i", scene_image,
                    "-i", plate, "-loop", "1", "-framerate", str(FPS), "-i", hook, *incoming,
                    "-filter_complex_threads", "4", "-filter_complex", filters,
                    "-map", "[out]", "-frames:v", str(frame_count), "-an", "-c:v", "libx264",
                    "-preset", "veryfast", "-crf", "14", "-threads", "4", clip)
                if not clip.is_file() or clip.stat().st_size <= 0:
                    raise RuntimeError("Primary scene encode produced no clip")
                audit("scene_encode", stage=f"scene_{i+1}", status="generated",
                      frames=frame_count, clip_bytes=clip.stat().st_size)
            except Exception as exc:
                log(f"WARN | scene {i+1} primary encode failed | {type(exc).__name__}: {str(exc)[:220]}")
                audit("scene_encode", stage=f"scene_{i+1}", status="fallback",
                      error=type(exc).__name__, frames=frame_count)
                # Retry only this scene with a low-complexity static-frame path.
                # The original image, caption timeline and scene duration remain unchanged.
                fallback_graph = (
                    "[0:v]scale=1080:1920:flags=lanczos,setsar=1[base];"
                    "[base][1:v]overlay=eof_action=repeat[plated];"
                    ( "[plated][2:v]overlay=eof_action=repeat,format=yuv420p[out]" if creative else
                      f"[plated][2:v]overlay=eof_action=repeat:enable='{hook_enable}',format=yuv420p[out]" )
                )
                run("ffmpeg", "-y", "-loglevel", "error",
                    "-loop", "1", "-framerate", str(FPS), "-i", scene_image,
                    "-loop", "1", "-framerate", str(FPS), "-i", plate,
                    "-loop", "1", "-framerate", str(FPS), "-i", hook,
                    "-filter_complex_threads", "2", "-filter_complex", fallback_graph,
                    "-map", "[out]", "-frames:v", str(frame_count), "-an",
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "18",
                    "-threads", "2", clip)
                if not clip.is_file() or clip.stat().st_size <= 0:
                    raise RuntimeError(f"Scene {i+1} fallback encode produced no clip")
                audit("scene_encode", stage=f"scene_{i+1}", status="recovered",
                      recovery="static_frame", frames=frame_count, clip_bytes=clip.stat().st_size)
                log(f"WARN | scene {i+1} recovered with static-frame encoding")
            clips.append(clip)
        listing = tmp / "clips.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips))
        subs = tmp / "captions.ass"
        word_inputs = []
        if creative:
            # Keep the timed token stream, but render each distinct word once as
            # transparent Pillow PNGs; FFmpeg only switches the cached overlays.
            stream = active_captions(subs, words, segments, body_frames, category=category)
            active_preset = get_chrome_preset(category)
            track = overlays.word_overlay_sequence(
                stream, tmp / "word_overlays", total_frames,
                chrome_stops=active_preset["stops"])
            word_inputs = ["-framerate", str(FPS), "-i", track]
            y = ACTIVE_WORD["center"][1] - overlays.WORD_HEIGHT // 2
            graph = (f"[0:v]settb=1/{FPS},setpts=N[base];"
                     f"[base][2:v]overlay=x=0:y={y}:shortest=1,format=yuv420p[vout]")
            caption_args = ["-filter_complex", graph, "-map", "[vout]"]
        else:
            stream = captions(narration, subs, category, plan, words, duration)
            caption_args = ["-vf", f"settb=1/{FPS},setpts=N,ass={subs}:fontsdir={FONT_DIR}", "-map", "0:v:0"]
        rapid = spec["mode"] == "speaker_word_rapid"
        manifest = {"category_id": category, "language": "en",
                    "narration_duration_sec": speech_duration,
                    "narration_target_seconds": plan.get("narration_target_seconds"),
                    "subscribe_outro_seconds": plan.get("outro_seconds", 0),
                    "scene_count": len(frame_counts), "subtitle_mode": spec["mode"],
                    "subtitle_preset": "word_highlight", "font": spec["font"],
                    "top_hook": hook_text, "hook_timing": {"start": 0.0,
                    "end": duration if fixed_hook or spec["hook"] == "persistent" else 2.0 if spec["hook"] == "first_2s" else 0.0,
                    "persist": fixed_hook or spec["hook"] == "persistent",
                    "design": "yellow_brush" if fixed_hook else "label_bar" if spec["hook"] == "persistent" else
                              "yellow_brush" if spec["hook"] == "first_2s" else "none",
                    "fade_out_duration": HOOK_DESIGN["fade_out_duration"] if not fixed_hook and spec["hook"] == "first_2s" else 0.0},
                    "speaker": {"label": label, **CAPTION_STYLE["speaker"]},
                    "bottom_scrim": CAPTION_STYLE["bottom_scrim"],
                    "word_stream": {**CAPTION_STYLE["word_stream"], "case": "upper" if rapid else "sentence",
                    "merge_short_function_words": False, "transition": "pop" if rapid else "fade",
                    "highlight_color": spec["color"] if rapid else None,
                    "pop_scale": 1.12 if rapid else 1.0, "pop_duration_sec": 0.09 if rapid else 0.0,
                    "tokens": stream}}
        if creative:
            manifest.update(subtitle_mode="single_word", subtitle_preset="metallic_png_overlay",
                            font=font_name, speaker=None, timing_source=timing_source,
                            hook_timing={"start": 0, "end": 0, "persist": False,
                                         "design": "thumbnail_only"},
                            word_stream={"y_ratio": ACTIVE_WORD["center"][1]/HEIGHT, "tokens": stream,
                                         "case": "upper", "merge_short_function_words": False,
                                         "default_color": active_preset["name"],
                                         "gradient_renderer": "pillow_transparent_word_png",
                                         "gradient_stops": [
                                             "#{0:02X}{1:02X}{2:02X}".format(*rgb)
                                             for _, rgb in active_preset["stops"]
                                         ],
                                         "outline_px": 8, "shadow_offset_px": 7,
                                         "font_size": 136, "long_word_font_size": 118,
                                         "pop_duration_sec": 0.06, "pop_scale": 1.14})
        if outro_frames:
            manifest["outro"] = {"start_frame": body_frames, "end_frame": total_frames,
                                 "start": body_duration, "end": duration, "label": "SUBSCRIBE FOR MORE",
                                 "speech": False, "source_scene": len(frame_counts)}
        cursor = 0
        manifest["scene_timeline"] = []
        for i, (segment, frames) in enumerate(zip(segments, frame_counts)):
            manifest["scene_timeline"].append({
                "start": round(cursor/FPS, 3), "end": round((cursor+frames)/FPS, 3),
                "narration": segment["text"], "motion": MOVES[-1 if outro_frames and i == len(frame_counts)-1 else i][0]})
            cursor += frames
        from .progress import artifact_write
        artifact_write("word_stream.json", manifest, stage_name="07_render", inputs={"narration": narration, "plan": plan})
        artifact_write("captions.ass", subs.read_text(encoding="utf-8"), stage_name="07_render")
        log(f"CAPTIONS | {len(stream)} timed blocks | {manifest['subtitle_mode']}")
        log(f"VIDEO | final encode | {WIDTH}x{HEIGHT} / {FPS} fps / {duration:.2f}s")
        music = output / "background.wav"
        if os.environ.get("SHORTS_SYNTH_MUSIC") == "1":
            create_bed(music, category, duration)
        else:
            try:
                generate_music(music, category, duration)
            except Exception as exc:
                log(f"WARN | MusicGen unavailable | {type(exc).__name__} | using synth")
                create_bed(music, category, duration)
        effects = tmp / "effects.wav"
        create_effects(effects, frame_counts, FPS, duration)
        from .mix import mix_tracks
        master = mix_tracks(fitted, music, effects, tmp, duration)
        # Burn captions during final encoding so the hook stays independent.
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
            "-i", master, *word_inputs, *caption_args, "-map", "1:a:0", "-r", str(FPS), "-fps_mode", "cfr",
            "-c:v", "libx264", "-preset", "fast", "-crf", "17", "-threads", "4",
            "-c:a", "aac", "-b:a", "192k", "-ac", "2", "-ar", "48000", "-t", f"{duration:.6f}", "-movflags", "+faststart",
            output / "short.mp4")
        final_video = output / "short.mp4"
        if not final_video.is_file() or final_video.stat().st_size <= 0:
            raise RuntimeError("Final video verification failed: MP4 is missing or empty")
        probe = subprocess.run(
            ["ffprobe", "-v", "error", "-show_entries",
             "format=duration:stream=codec_type,codec_name,width,height,avg_frame_rate",
             "-of", "json", str(final_video)],
            check=True, capture_output=True, text=True,
        )
        metadata = json.loads(probe.stdout)
        video_streams = [s for s in metadata.get("streams", []) if s.get("codec_type") == "video"]
        audio_streams = [s for s in metadata.get("streams", []) if s.get("codec_type") == "audio"]
        if not video_streams or not audio_streams:
            raise RuntimeError("Final video verification failed: video or audio stream missing")
        video_stream = video_streams[0]
        if (video_stream.get("codec_name") != "h264"
                or video_stream.get("width") != WIDTH
                or video_stream.get("height") != HEIGHT):
            raise RuntimeError("Final video verification failed: unexpected codec or dimensions")
        actual_duration = float(metadata.get("format", {}).get("duration", 0))
        if actual_duration <= 0 or abs(actual_duration - duration) > (1 / FPS) + 0.08:
            raise RuntimeError(
                f"Final video verification failed: duration {actual_duration:.3f}s "
                f"does not match expected {duration:.3f}s"
            )
        audit("final_video_verification", status="passed", path=str(final_video),
              bytes=final_video.stat().st_size, duration=round(actual_duration, 3),
              width=WIDTH, height=HEIGHT, video_codec=video_stream.get("codec_name"),
              audio_codec=audio_streams[0].get("codec_name"))
        log(f"OUTPUT | verified short.mp4 | H.264 {WIDTH}x{HEIGHT} | "
            f"{actual_duration:.2f}s | {final_video.stat().st_size} bytes")
