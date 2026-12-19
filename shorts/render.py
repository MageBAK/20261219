"""Compose graphics and six centered Ken Burns clips into a 30-second Short."""
import subprocess
import tempfile
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

FPS = 24
WIDTH, HEIGHT = 1080, 1920
FONT = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"


def run(*args):
    subprocess.run([str(arg) for arg in args], check=True)


def font(size):
    return ImageFont.truetype(FONT, size)


def fit_text(draw, text, max_width, size):
    while size > 18 and draw.textlength(text, font=font(size)) > max_width:
        size -= 2
    return font(size)


def banner(text, path, thumbnail=False):
    canvas = Image.new("RGBA", (WIDTH, HEIGHT))
    draw = ImageDraw.Draw(canvas)
    y = 960 if thumbnail else 210
    f = fit_text(draw, text, WIDTH - 130, 90 if thumbnail else 64)
    box = draw.textbbox((0, 0), text, font=f)
    w, h = box[2] - box[0], box[3] - box[1]
    draw.rounded_rectangle((WIDTH/2-w/2-28, y-h/2-24, WIDTH/2+w/2+28, y+h/2+24),
                           radius=18, fill=(15, 20, 30, 220))
    draw.text((WIDTH/2, y), text, font=f, anchor="mm", fill="#FFE36B",
              stroke_width=2, stroke_fill="#141414")
    canvas.save(path)


def ass_time(seconds):
    centis = round(seconds * 100)
    return f"{centis//360000}:{centis//6000%60:02d}:{centis//100%60:02d}.{centis%100:02d}"


def captions(narration, path):
    words = narration.split()
    header = """[Script Info]
ScriptType: v4.00+
PlayResX: 1080
PlayResY: 1920
[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,DejaVu Sans,62,&H00FFFFFF,&H00FFFFFF,&H00101010,&H00101010,-1,0,0,0,100,100,0,0,1,4,2,5,50,50,0,1
[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""
    events = []
    for i in range(0, len(words), 3):
        start, end = 30 * i / len(words), 30 * min(i+3, len(words)) / len(words)
        # ASS control characters are escaped or removed.
        text = " ".join(words[i:i+3]).replace("\\", "").replace("{", "").replace("}", "")
        events.append(f"Dialogue: 0,{ass_time(start)},{ass_time(end)},Default,,0,0,0,,{{\\pos(540,1260)}}{text}\n")
    path.write_text(header + "".join(events), encoding="utf-8")


def render(narration, plan, images, output):
    images, output = Path(images).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        hook = tmp / "hook.png"
        banner(plan["top_hook"], hook)
        thumb_overlay = tmp / "thumb_overlay.png"
        banner(plan["thumbnail"]["subtitle"], thumb_overlay, True)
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
            filters = (f"[0:v]scale=1440:2560,zoompan=z='{z}':x='iw/2-iw/zoom/2':"
                       f"y='ih/2-ih/zoom/2':d=120:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1[base];"
                       "[base][1:v]overlay=eof_action=repeat,format=yuv420p[out]")
            run("ffmpeg", "-y", "-loglevel", "error", "-i", images / f"{i+1:02d}.png",
                "-i", hook, "-filter_complex_threads", "1", "-filter_complex", filters,
                "-map", "[out]", "-frames:v", "120", "-an", "-c:v", "libx264",
                "-preset", "ultrafast", "-crf", "23", "-threads", "2", clip)
            clips.append(clip)
        listing = tmp / "clips.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips))
        subs = tmp / "captions.ass"
        captions(narration, subs)
        # Burn captions during final encoding so the hook stays independent.
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
            "-i", fitted, "-vf", f"ass={subs}", "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", "-threads", "2",
            "-c:a", "aac", "-b:a", "128k", "-t", "30", "-movflags", "+faststart",
            output / "short.mp4")
