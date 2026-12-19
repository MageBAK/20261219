"""Render category-specific graphics and centered Ken Burns clips."""
import json
import re
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .fonts import FONT_DIR, font_path
from .progress import log
from .music import create_bed
from .musicgen import generate_music
from .styles import (WIDTH, HEIGHT, FPS, HOOK_Y, CAPTION_Y, CAPTION_BOUNDS,
                     SPEAKER_Y, BASE_FONT_SIZE, CAPTION_STYLE, HOOK_DESIGN, speaker_color, style)
from .timing import synthesize, word_times, merge_functions, normalized, scene_segments, scene_frame_counts


def run(*args):
    try:
        subprocess.run([str(arg) for arg in args], check=True)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"{Path(str(args[0])).name} failed (exit {exc.returncode}); see stderr above") from exc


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


def hook_banner(text, path, category):
    spec = style(category)
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    y = HOOK_Y
    if spec["hook"] == "first_2s":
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
    font = category_font(category, BASE_FONT_SIZE).getname()[0]
    word_style = CAPTION_STYLE["word_stream"]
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
        _, size = fit_font(text, category, round(BASE_FONT_SIZE*word_style["font_scale"]),
                           850, 105)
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
        hook_banner(plan["top_hook"], hook, category)
        plate = tmp / "backplate.png"
        label = backplate(plate, plan, category)
        wav = tmp / "speech.wav"
        log("AUDIO | synthesizing English speech")
        try:
            words, duration = synthesize(narration, wav, category)
        except Exception as exc:
            log(f"WARNING | eSpeak unavailable | {type(exc).__name__}; using silent audio")
            import wave
            with wave.open(str(wav), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(22050)
                audio.writeframes(b"\x00\x00" * (22050 * 30))
            duration = 30.0
            words = word_times(narration, [], duration)
        log(f"AUDIO | {duration:.1f}s source | {len(words)} words | target 30s")
        tempo = max(1.0, duration / 30)
        speed = tempo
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
        # Keep brisk speech at its natural rate. Only accelerate audio longer than 30s.
        words = [{**word, "start": word["start"] / tempo, "end": word["end"] / tempo}
                 for word in words]
        duration = 30.0
        frame_counts = scene_frame_counts(narration, words, duration, FPS)
        segments = scene_segments(narration)
        clips = []
        for i, frame_count in enumerate(frame_counts):
            log(f"VIDEO | scene {i+1}/6 | {frame_count/FPS:.2f}s | {segments[i]['text']}")
            clip = tmp / f"clip{i}.mp4"
            # Each scene starts at exactly 100% or 108%, then moves toward the other bound.
            progress = max(1, frame_count - 1)
            z = (f"min(1.08,1+0.08*on/{progress})" if i % 2 == 0
                 else f"max(1,1.08-0.08*on/{progress})")
            hook_enable = "1" if spec["hook"] == "persistent" else ("lt(t,2)" if spec["hook"] == "first_2s" and i == 0 else "0")
            hook_filter = "null"
            if spec["hook"] == "first_2s" and i == 0:
                hook_filter = (f"format=rgba,fade=t=out:st={HOOK_DESIGN['fade_out_start']}:"
                               f"d={HOOK_DESIGN['fade_out_duration']}:alpha=1")
            filters = (f"[0:v]scale=1440:2560,zoompan=z='{z}':x='iw/2-iw/zoom/2':"
                       f"y='ih/2-ih/zoom/2':d={frame_count}:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1[base];"
                       "[base][1:v]overlay=eof_action=repeat[plate];"
                       f"[2:v]{hook_filter}[hook_layer];"
                       f"[plate][hook_layer]overlay=eof_action=repeat:enable='{hook_enable}',format=yuv420p[out]")
            run("ffmpeg", "-y", "-loglevel", "error", "-i", images / f"{i+1:02d}.png",
                "-i", plate, "-loop", "1", "-framerate", str(FPS), "-i", hook, "-filter_complex_threads", "1", "-filter_complex", filters,
                "-map", "[out]", "-frames:v", str(frame_count), "-an", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "23", "-threads", "2", clip)
            clips.append(clip)
        listing = tmp / "clips.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips))
        subs = tmp / "captions.ass"
        stream = captions(narration, subs, category, plan, words, duration)
        rapid = spec["mode"] == "speaker_word_rapid"
        manifest = {"category_id": category, "language": "en", "subtitle_mode": spec["mode"],
                    "subtitle_preset": "word_highlight", "font": spec["font"],
                    "top_hook": hook_text, "hook_timing": {"start": 0.0,
                    "end": 30.0 if spec["hook"] == "persistent" else 2.0 if spec["hook"] == "first_2s" else 0.0,
                    "persist": spec["hook"] == "persistent",
                    "design": "label_bar" if spec["hook"] == "persistent" else
                              "yellow_brush" if spec["hook"] == "first_2s" else "none",
                    "fade_out_duration": HOOK_DESIGN["fade_out_duration"] if spec["hook"] == "first_2s" else 0.0},
                    "speaker": {"label": label, **CAPTION_STYLE["speaker"]},
                    "bottom_scrim": CAPTION_STYLE["bottom_scrim"],
                    "word_stream": {**CAPTION_STYLE["word_stream"], "case": "upper" if rapid else "sentence",
                    "merge_short_function_words": rapid, "transition": "pop" if rapid else "fade",
                    "highlight_color": spec["color"] if rapid else None,
                    "pop_scale": 1.12 if rapid else 1.0, "pop_duration_sec": 0.09 if rapid else 0.0,
                    "tokens": stream}}
        cursor = 0
        manifest["scene_timeline"] = []
        for segment, frames in zip(segments, frame_counts):
            manifest["scene_timeline"].append({
                "start": round(cursor/FPS, 3), "end": round((cursor+frames)/FPS, 3),
                "narration": segment["text"]})
            cursor += frames
        (output / "word_stream.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        log(f"CAPTIONS | {len(stream)} timed blocks | {spec['mode']}")
        log("VIDEO | final encode | 1080x1920 / 24 fps / 30s")
        music = tmp / "background.wav"
        audio_inputs, audio_mapping = [], ["-map", "1:a:0"]
        try:
            try:
                generate_music(music, category)
            except Exception as exc:
                log(f"WARNING | MusicGen unavailable | {type(exc).__name__}: {str(exc)[:240]}; using synth bed")
                create_bed(music, category)
            audio_inputs = ["-i", music]
            audio_mapping = ["-filter_complex",
                             "[2:a]volume=0.70[bed];"
                             "[1:a][bed]amix=inputs=2:duration=first:normalize=0,"
                             "alimiter=limit=0.95:level=0:latency=1[mix]",
                             "-map", "[mix]"]
        except Exception as exc:
            log(f"WARNING | background music unavailable | {type(exc).__name__}; using voice only")
        # Burn captions during final encoding so the hook stays independent.
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
            "-i", fitted, *audio_inputs, "-vf", f"ass={subs}:fontsdir={FONT_DIR}", "-map", "0:v:0", *audio_mapping,
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "2",
            "-c:a", "aac", "-b:a", "128k", "-t", "30", "-movflags", "+faststart",
            output / "short.mp4")
