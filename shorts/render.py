"""Render category-specific graphics and centered Ken Burns clips."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .fonts import FONT_DIR, font_path
from .styles import (WIDTH, HEIGHT, FPS, HOOK_Y, CAPTION_Y, THUMB_Y, CAPTION_BOUNDS,
                     SPEAKER_Y, speaker_color, style)
from .timing import synthesize, word_times, merge_functions, normalized


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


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


def banner(text, path, category, thumbnail=False):
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    y = THUMB_Y if thumbnail else HOOK_Y
    size = 72 if thumbnail else 48
    font, _ = fit_font(text, category, size, 610 if thumbnail else 720, 58)
    if thumbnail:
        # A controlled foreground plaque keeps the text aligned even when
        # the generated background sign appears elsewhere.
        palettes = {
            1: ("#36251A", "#D8A866"), 2: ("#162235", "#F25D77"),
            10: ("#251525", "#E84E55"), 15: ("#674728", "#DBB777"),
            17: ("#281A1A", "#F34E4E"), 19: ("#2B3443", "#E5B676"),
            20: ("#1C2028", "#F4B84C"), 22: ("#DDD0B5", "#A88D68"),
            23: ("#261738", "#F7C84B"), 24: ("#392B35", "#E9C789"),
            25: ("#332B29", "#DD5656"), 26: ("#A67C4D", "#E6C99C"),
            27: ("#253D35", "#D8E6D5"), 28: ("#18262D", "#4BDCE5"),
            29: ("#384136", "#B7A078"),
        }
        base, rim = palettes.get(int(category) if str(category).isdigit() else 24, palettes[24])
        draw.rounded_rectangle((188, y-65, 892, y+72), radius=18, fill=(0, 0, 0, 125))
        draw.rounded_rectangle((188, y-70, 892, y+65), radius=14,
                               fill=base, outline=rim, width=5)
        draw.line((207, y-49, 873, y-49), fill=rim, width=2)
        draw.text((WIDTH/2+2, y+2), text, font=font, anchor="mm", fill="#111111")
        draw.text((WIDTH/2, y), text, font=font, anchor="mm", fill="#FFF1CC")
    else:
        draw.rounded_rectangle((162, y-35, 918, y+35),
                               radius=12, fill=(15, 20, 30, 210))
        draw.text((WIDTH/2, y), text, font=font, anchor="mm", fill="#FFE36B")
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
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    # The gradient is independent of the time-limited top hook.
    for y in range(round(HEIGHT*.53), round(HEIGHT*.72)):
        ratio = y / HEIGHT
        opacity = max(0, min(1, (ratio-.53)/.035, (.72-ratio)/.04))
        draw.line((0, y, WIDTH, y), fill=(5, 8, 14, round(165*opacity)))
    font, _ = fit_font(label, category, 36, 650, 38)
    draw.text((497, SPEAKER_Y), label, font=font, anchor="mm",
              fill=speaker_color(label, spec), stroke_width=2, stroke_fill="#101010")
    canvas.save(path)
    return label


def make_stream(words, duration, category, plan=None):
    spec = style(category)
    rapid = spec["mode"] == "speaker_word_rapid"
    scaled = [{"text": w["text"], "start": 30*w["start"]/duration,
               "end": 30*w["end"]/duration} for w in words] if duration > 0 else []
    if rapid:
        chunks = merge_functions(scaled)
    else:
        chunks = [{"text": " ".join(w["text"] for w in scaled[i:i+4]),
                   "start": scaled[i]["start"], "end": scaled[min(i+4,len(scaled))-1]["end"]}
                  for i in range(0, len(scaled), 4)]
    nouns = {normalized(w) for w in (plan or {}).get("highlight_words", []) if isinstance(w, str)}
    for chunk in chunks:
        raw = chunk["text"]
        chunk["highlight"] = rapid and any(normalized(w) in nouns for w in raw.split())
        chunk["text"] = raw.upper() if rapid else raw
    return chunks


def captions(narration, path, category=24, plan=None, words=None, duration=30):
    spec = style(category)
    rapid = spec["mode"] == "speaker_word_rapid"
    if words is None:
        words = word_times(narration, [], 30)
    stream = make_stream(words, duration, category, plan)
    font = category_font(category, 48).getname()[0]
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},48,&H00FFFFFF,&H00FFFFFF,&H00101010,&H80000000,0,0,0,0,100,100,0,0,1,3,1,5,108,194,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    nouns = {normalized(w) for w in (plan or {}).get("highlight_words", []) if isinstance(w, str)}
    events = []
    for token in stream:
        text = token["text"].replace("\\", "").replace("{", "").replace("}", "")
        _, size = fit_font(text, category, 48, 600 if rapid else 690, 42)
        parts = text.split()
        if rapid and spec["color"]:
            parts = [r"{\c" + ass_color(spec["color"]) + "}" + w + r"{\c&HFFFFFF&}"
                     if normalized(w) in nouns else w for w in parts]
        transition = (r"\fscx112\fscy112\t(0,90,\fscx100\fscy100)" if rapid else r"\fad(140,140)")
        tags = r"{\q2\fs" + str(size) + r"\pos(497," + str(CAPTION_Y) + ")" + transition + "}"
        events.append(f"Dialogue: 0,{ass_time(token['start'])},{ass_time(token['end'])},Default,,0,0,0,,{tags}{' '.join(parts)}\n")
    path.write_text(header + "".join(events), encoding="utf-8")
    return stream


def render(narration, plan, images, output, category=24):
    spec = style(category)
    images, output = Path(images).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        hook = tmp / "hook.png"
        hook_text = ((spec["tag"] + " | ") if spec["hook"] in ("persistent", "fixed") else "") + plan["top_hook"]
        if spec["mode"] == "speaker_word_rapid":
            hook_text = hook_text.upper()
        banner(hook_text, hook, category)
        plate = tmp / "backplate.png"
        label = backplate(plate, plan, category)
        thumb_overlay = tmp / "thumb_overlay.png"
        banner(plan["thumbnail"]["subtitle"], thumb_overlay, category, True)
        with Image.open(images / "00.png") as base, Image.open(thumb_overlay) as overlay:
            Image.alpha_composite(base.convert("RGBA"), overlay.convert("RGBA")).convert("RGB").save(output / "thumbnail.png")
        wav = tmp / "speech.wav"
        words, duration = synthesize(narration, wav)
        speed = duration / 30
        factors = []
        while speed > 2:
            factors.append(2)
            speed /= 2
        while speed < 0.5:
            factors.append(0.5)
            speed /= 0.5
        factors.append(speed)
        audio_filter = ",".join(f"atempo={x:.6f}" for x in factors) + ",apad,atrim=duration=30"
        fitted = tmp / "fitted.wav"
        run("ffmpeg", "-y", "-loglevel", "error", "-i", wav, "-af", audio_filter, fitted)
        clips = []
        for i in range(6):
            clip = tmp / f"clip{i}.mp4"
            # Each scene starts at exactly 100% or 108%, then moves toward the other bound.
            z = "min(1.08,1+0.08*on/119)" if i % 2 == 0 else "max(1,1.08-0.08*on/119)"
            hook_enable = "1" if spec["hook"] == "persistent" else ("lt(t,2)" if spec["hook"] == "first_2s" and i == 0 else "0")
            filters = (f"[0:v]scale=1440:2560,zoompan=z='{z}':x='iw/2-iw/zoom/2':"
                       f"y='ih/2-ih/zoom/2':d=120:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1[base];"
                       "[base][1:v]overlay=eof_action=repeat[plate];"
                       f"[plate][2:v]overlay=eof_action=repeat:enable='{hook_enable}',format=yuv420p[out]")
            run("ffmpeg", "-y", "-loglevel", "error", "-i", images / f"{i+1:02d}.png",
                "-i", plate, "-i", hook, "-filter_complex_threads", "1", "-filter_complex", filters,
                "-map", "[out]", "-frames:v", "120", "-an", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "23", "-threads", "2", clip)
            clips.append(clip)
        listing = tmp / "clips.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips))
        subs = tmp / "captions.ass"
        stream = captions(narration, subs, category, plan, words, duration)
        rapid = spec["mode"] == "speaker_word_rapid"
        manifest = {"category_id": category, "language": "en", "subtitle_mode": spec["mode"],
                    "font": spec["font"], "thumbnail_text": plan["thumbnail"]["subtitle"],
                    "top_hook": hook_text, "hook_timing": {"start": 0.0,
                    "end": 30.0 if spec["hook"] == "persistent" else 2.0 if spec["hook"] == "first_2s" else 0.0,
                    "persist": spec["hook"] == "persistent"},
                    "speaker": {"label": label, "color": speaker_color(label, spec), "y_ratio": 0.60},
                    "word_stream": {"y_ratio": 0.645, "case": "upper" if rapid else "sentence",
                    "merge_short_function_words": rapid, "transition": "pop" if rapid else "fade",
                    "pop_scale": 1.12 if rapid else 1.0, "pop_duration_sec": 0.09 if rapid else 0.0,
                    "tokens": stream}}
        (output / "word_stream.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        # Burn captions during final encoding so the hook stays independent.
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
            "-i", fitted, "-vf", f"ass={subs}:fontsdir={FONT_DIR}", "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "2",
            "-c:a", "aac", "-b:a", "128k", "-t", "30", "-movflags", "+faststart",
            output / "short.mp4")
