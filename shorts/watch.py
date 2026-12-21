"""Layered pocket watch for first-person forest scenes."""
import math

from PIL import Image, ImageDraw, ImageFilter


def watch_layers(size):
    case = Image.new("RGBA", (1200, 1200))
    pen = ImageDraw.Draw(case)
    pen.ellipse((120, 152, 1080, 1112), fill=(0, 0, 0, 165))
    case = case.filter(ImageFilter.GaussianBlur(35))
    pen = ImageDraw.Draw(case)
    for width, color in ((35, "#4A2612"), (27, "#DB9338"), (10, "#FFF0AF")):
        pen.ellipse((514, 8, 686, 180), outline=color, width=width)
    pen.rounded_rectangle((540, 105, 660, 190), 20, fill="#CD8631", outline="#412014", width=8)
    for x in range(552, 660, 13):
        pen.line((x, 116, x, 165), fill="#FFDF82", width=5)

    def circle(radius, color):
        pen.ellipse((600-radius, 600-radius, 600+radius, 600+radius), fill=color)

    for radius, color in ((488, "#361C11"), (478, "#AD5B1D"), (468, "#FFE594"),
                          (457, "#AF6820"), (441, "#5A2E17"), (428, "#FBD27A"),
                          (418, "#100F16"), (398, "#193339"), (329, "#BF9458"),
                          (324, "#0D202A")):
        circle(radius, color)
    for r, start, stop in [(465, 198, 329), (438, 25, 140), (420, 205, 285)]:
        pen.arc((600-r, 600-r, 600+r, 600+r), start, stop, "#FFFBCA", 11)

    def point(tick, r):
        angle = math.pi * tick / 30
        return 600 + r * math.sin(angle), 600 - r * math.cos(angle)

    for i in range(60):
        major = i % 5 == 0
        pen.line([point(i, 380), point(i, 315 if major else 355)],
                 "#FFE899" if major else "#ABB9AC", 17 if major else 5)
    for i in (0, 15, 30, 45):
        pen.polygon([point(i, 310), point(i-1, 270), point(i, 229), point(i+1, 270)], "#FFE899")
    pen.polygon([point(50, 252), point(35, 33), point(20, 86), point(5, 33)], "#F8D47C")
    pen.line([point(50, 80), point(50, 209)], fill="#614423", width=6)
    hand = Image.new("RGBA", case.size)
    pen = ImageDraw.Draw(hand)
    pen.polygon([point(8, 359), point(-7, 23), point(38, 118), point(23, 23)], "#FF6740")
    pen.line([point(8, 48), point(8, 274)], "#FFEDBD", 7)
    circle(37, "#6C3017")
    circle(28, "#FFE293")
    circle(13, "#FF6A39")
    return tuple(layer.resize((size, size), Image.Resampling.LANCZOS) for layer in (case, hand))


def speed(text, previous=0.65):
    import re
    if re.search(r"\b(?:back\w*|rewind\w*|reverse\w*)\b", text, re.I):
        return -1.25
    if re.search(r"\b(?:freez\w*|frozen|still|stop\w*|halt\w*|silent)\b", text, re.I):
        return 0
    if re.search(r"\b(?:jump\w*|rush\w*|run\w*|faster|spin\w*)\b", text, re.I):
        return 1.6
    if re.search(r"\b(?:slow\w*|slack\w*|dip\w*)\b", text, re.I):
        return 0.20
    if not previous and re.search(r"\b(?:step\w*|walk\w*|mov\w*)\b", text, re.I):
        return 0.65
    return previous
