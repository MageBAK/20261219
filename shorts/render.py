"""Render silent vertical videos with centered Ken Burns motion and a top hook."""
import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .fonts import font_path
from .progress import log
from .styles import WIDTH, HEIGHT, FPS, HOOK_Y, HOOK_DESIGN, style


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
        font, _ = fit_font(text, category, 48, 730, 48)
        width = draw.textlength(text, font=font)
        left, right = round(WIDTH/2-width/2-22), round(WIDTH/2+width/2+22)
        # Brush edges remain inside the hook safe area.
        draw.polygon([(left+8,y-32),(right-5,y-32),(right,y-24),(right-8,y-12),
                      (right-2,y-3),(right-12,y+10),(right-5,y+20),(right-15,y+32),
                      (left-8,y+32),(left+1,y+22),(left-5,y+12),(left+5,y-2),
                      (left-2,y-14)], fill="#FFD60A")
        x = WIDTH/2-width/2
        words = text.split()
        for i, word in enumerate(words):
            draw.text((x,y), word, font=font, anchor="lm",
                      fill="#FF3B30" if i == len(words)-1 else "#101010")
            x += draw.textlength(word+" ", font=font)
    elif spec["hook"] == "persistent":
        label = spec["tag"]
        text = text.upper()
        font, _ = fit_font(label + " | " + text, category, 42, 750, 46)
        lw = draw.textlength(label, font=font) + 30
        tw = draw.textlength(text, font=font) + 30
        left = (WIDTH-lw-tw)/2
        right = left+lw+tw
        draw.rounded_rectangle((left,y-30,right,y+30), radius=9, fill="#FFFFFF")
        draw.rounded_rectangle((left,y-30,left+lw,y+30), radius=9, fill="#FF3B30")
        draw.text((left+lw/2,y), label, font=font, anchor="mm", fill="#FFFFFF")
        draw.text((left+lw+tw/2,y), text, font=font, anchor="mm", fill="#101010")
    canvas.save(path)


def render(plan, images, output, category=24):
    spec = style(category)
    images, output = Path(images).resolve(), Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as temp:
        tmp = Path(temp)
        hook = tmp / "hook.png"
        hook_banner(plan["top_hook"], hook, category)
        clips = []
        for i in range(6):
            log(f"VIDEO | scene {i+1}/6 | Ken Burns 100–108%")
            clip = tmp / f"clip{i}.mp4"
            z = "min(1.08,1+0.08*on/119)" if i % 2 == 0 else "max(1,1.08-0.08*on/119)"
            enable = "1" if spec["hook"] == "persistent" else (
                "lt(t,2)" if spec["hook"] == "first_2s" and i == 0 else "0")
            effect = "null"
            if spec["hook"] == "first_2s" and i == 0:
                effect = (f"format=rgba,fade=t=out:st={HOOK_DESIGN['fade_out_start']}:"
                          f"d={HOOK_DESIGN['fade_out_duration']}:alpha=1")
            filters = (f"[0:v]scale=1440:2560,zoompan=z='{z}':x='iw/2-iw/zoom/2':"
                       f"y='ih/2-ih/zoom/2':d=120:s={WIDTH}x{HEIGHT}:fps={FPS},setsar=1[base];"
                       f"[1:v]{effect}[hook_layer];"
                       f"[base][hook_layer]overlay=eof_action=repeat:enable='{enable}',format=yuv420p[out]")
            run("ffmpeg", "-y", "-loglevel", "error", "-i", images / f"{i+1:02d}.png",
                "-loop", "1", "-framerate", str(FPS), "-i", hook, "-filter_complex_threads", "1",
                "-filter_complex", filters, "-map", "[out]", "-frames:v", "120", "-an",
                "-c:v", "libx264", "-preset", "ultrafast", "-crf", "23", "-threads", "2", clip)
            clips.append(clip)
        listing = tmp / "clips.txt"
        listing.write_text("".join(f"file '{p.name}'\n" for p in clips), encoding="utf-8")
        log("VIDEO | joining six silent scenes")
        run("ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", listing,
            "-map", "0:v:0", "-c:v", "copy", "-an", "-t", "30", "-movflags", "+faststart",
            output / "short.mp4")
