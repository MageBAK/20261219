"""Render category-specific graphics and centered Ken Burns clips."""
import subprocess
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .fonts import FONT_DIR, font_path
from .styles import WIDTH, HEIGHT, FPS, HOOK_Y, CAPTION_Y, THUMB_Y, CAPTION_BOUNDS, style


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def category_font(category, size):
    return ImageFont.truetype(str(font_path(style(category)["font"])), size)


def fit_font(text, category, size, max_width, max_height):
    while size >= 8:
        font = category_font(category, size)
        left, top, right, bottom = font.getbbox(text)
        if right - left <= max_width and bottom - top <= max_height:
            return font, size
        size -= 2
    raise ValueError("Text cannot fit within the layout bounds")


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


def clean_word(word):
    return "".join(c for c in word.casefold() if c.isalnum())


def captions(narration, path, category=24, plan=None):
    spec = style(category)
    words = narration.split()
    font = category_font(category, 48).getname()[0]
    nouns = {clean_word(w) for w in (plan or {}).get("highlight_words", []) if isinstance(w, str)}
    color = {"레드": "&H004040FF&", "옐로": "&H006BEBFF&", "시안": "&H00FFFF00&"}.get(spec["highlight"])
    # Each preset has its own outline, shadow and box treatment.
    preset = {
        "cinematic_minimal": (1, 2, 1, "&H00101010"),
        "word_highlight": (1, 4, 1, "&H00101010"),
        "film_caption": (3, 5, 0, "&H70101010"),
        "editorial_box": (3, 8, 0, "&H601E140F"),
    }[spec["preset"]]
    border, outline_width, shadow, outline = preset
    header = f"""[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
WrapStyle: 2
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,{font},48,&H00FFFFFF,&H00FFFFFF,{outline},&H80000000,0,0,0,0,100,100,0,0,{border},{outline_width},{shadow},5,108,194,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    step = spec["words"]
    for i in range(0, len(words), step):
        start, end = 30*i/len(words), 30*min(i+step, len(words))/len(words)
        chunk = [w.replace("\\", "").replace("{", "").replace("}", "") for w in words[i:i+step]]
        # Reserve room for the background and ASS font metric differences.
        left, top, right, bottom = CAPTION_BOUNDS
        _, size = fit_font(" ".join(chunk), category, 48, right-left-88, bottom-top-22)
        if color:
            for j, w in enumerate(chunk):
                if clean_word(w) in nouns:
                    chunk[j] = r"{\c" + color + "}" + w + r"{\c&HFFFFFF&}"
                    break
        anim = {"fade": r"\fad(120,120)", "pop": r"\fscx90\fscy90\t(0,120,\fscx100\fscy100)"}.get(spec["animation"], "")
        tags = r"{\q2\fs" + str(size) + r"\pos(" + str((left+right)//2) + "," + str(CAPTION_Y) + ")" + anim + "}"
        events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{tags}{' '.join(chunk)}\n")
    path.write_text(header + "".join(events), encoding="utf-8")


def render(narration, plan, images, output, category=24):
    spec = style(category)
    images, output = Path(images).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        hook = tmp / "hook.png"
        hook_text = ((spec["tag"] + " | ") if spec["hook"] in ("고정", "fixed") else "") + plan["top_hook"]
        banner(hook_text, hook, category)
        thumb_overlay = tmp / "thumb_overlay.png"
        banner(plan["thumbnail"]["subtitle"], thumb_overlay, category, True)
        with Image.open(images / "00.png") as base, Image.open(thumb_overlay) as overlay:
            Image.alpha_composite(base.convert("RGBA"), overlay.convert("RGBA")).convert("RGB").save(output / "thumbnail.png")
        wav = tmp / "speech.wav"
        run("espeak-ng", "-v", "en-us", "-s", "150", "-w", wav, "--", narration)
        with wave.open(str(wav)) as audio:
            duration = audio.getnframes() / audio.getframerate()
        if duration <= 0:
            raise ValueError("Empty speech")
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
            hook_enable = "1" if spec["hook"] == "고정" else ("lt(t,2)" if spec["hook"] == "0~2초" and i == 0 else "0")
            filters = (f"[0:v]scale=1440:2560,zoompan=z='{z}':x='iw/2-iw/zoom/2':"
                       f"y='ih/2-ih/zoom/2':d=120:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1[base];"
                       f"[base][1:v]overlay=eof_action=repeat:enable='{hook_enable}',format=yuv420p[out]")
            run("ffmpeg", "-y", "-loglevel", "error", "-i", images / f"{i+1:02d}.png",
                "-i", hook, "-filter_complex_threads", "1", "-filter_complex", filters,
                "-map", "[out]", "-frames:v", "120", "-an", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "23", "-threads", "2", clip)
            clips.append(clip)
        listing = tmp / "clips.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips))
        subs = tmp / "captions.ass"
        captions(narration, subs, category, plan)
        # Burn captions during final encoding so the hook stays independent.
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
            "-i", fitted, "-vf", f"ass={subs}:fontsdir={FONT_DIR}", "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "2",
            "-c:a", "aac", "-b:a", "128k", "-t", "30", "-movflags", "+faststart",
            output / "short.mp4")
