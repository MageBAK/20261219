"""Render accurately proportioned national flag artwork on a lit studio canvas.

Flag geometry from https://github.com/hampusborgos/country-flags
The upstream project sources public-domain national flag designs from Wikimedia Commons.
The embedded images are palette-optimized raster exports of svg/gb.svg and svg/au.svg.
"""
import base64
import io
import re

import numpy as np
from PIL import Image, ImageFilter

FLAGS = {
    "gb": (
    "iVBORw0KGgoAAAANSUhEUgAABLAAAAJYBAMAAACAyAIpAAAAMFBMVEX////88/XU2ubxx8/N0+LsrLfjh5Zfc6DXUGbVR15OZJbM"
    "JEAEJGsCImoBIWnIEC5DQCNSAAALkklEQVR42u3dv4oc2RnG4eoPX8CygWNlA7oCK3O67AWYBSFw4sh7NevIiUEIhHMLpY5sX4FB"
    "mWIHwhdgGAf6NzPqmenqOm9Vd3/PLyxET3fVwzmi6hRn98vP09KuXj+ZzrDv9xy7XvB5uz3HPpzjibl++3zf4V//9beHf8af6o+/"
    "LP4i7356P+liGuLq55rI0nhXU01kabyrqSayNN7VVBNZGu/qIyyyNNjVJ1hkaayrz7DI0lBXX2CRxdVIV19hkcXVQFc3YJHF1ThX"
    "N2GRxdUwV7dgkcXVKFe3YZHF1SBXd2CRxdUYV3dhkcXVEFffwCKLqxGuvoVFFlcDXO2BRRZXy13tg0UWV4td7YVFFldLXe2HRRZX"
    "C13dA4ssrpa5ug8WWVwtcnUvLLK4WuLqflhkcbXA1QOwyOLqeFcPwSKLq6NdPQiLLK6OdfUwLLK4OtLVI7DI4uo4V4/BIouro1w9"
    "Cossro5x9Tgssrg6wtUBsMjiar6rQ2CRxdVsVwfBIourua4Og0UWVzNdHQiLLK7muToUFllczXJ1MCyyuJrj6nBYZHE1w9UMWGRx"
    "NWN7nPo7WVyNdzXV78jiaryrqf5DFlfjXU01kcXVeFdTTWRxNd7VVBNZXI139fF2A1lcDXb16T4WWVyNdfX5BilZXA119eXO++qy"
    "nv/XVV/B1ZuNXH19pLO2rH//YMxaYbx6sZGrG88KzYbmwXGubj6EJourYa5urW4gi6tRrm4vmyGLq0Gu7qzHIourMa7uLvQji6sh"
    "rr5ZQUoWVyNcfbs0mSyuBrjas+adLK6Wu9r3MgVZXC12tfctHbK4Wupq/+tfZHG1GNbLk5BlrcMwV29OwtXT+vHVKciy1mHYePXi"
    "FFxdvardDychy2x4SfPg1esnNZHF1XhXU01kcTXe1VQTWVyNd/XxdgNZXA129ek+FllcjXX1+QYpWVwNdfXlzjtZXI109fWRDllc"
    "DXR141khWVyNc3XzITRZXA1zdWt1A1lcjXJ1e9kMWVwNcnVnPRZZXI1xdXehH1lcDXH1zQpSsrga4erbpclkcTXA1Z4172RxtdzV"
    "vpcpyOJqsau9b+mQxdVSV/tf/yKLq4Wu7tlWjiyulrm6b79Csrha5OrejTDJ4mqJq/t3WCWLqwWuHti6lyyujnf10J7QZHF1tKsH"
    "Nxsni6tjXT28iz1ZXB3p6mFYZHF1pKtHYJHF1XGuHoNFFldHuXoUFllcHePqcVhkcXWEqwNgkcXVfFeHwCKLq9muDoJFFldzXR0G"
    "iyyuZro6EBZZXM1zdSgssria5epgWGRxNcfV4bDI4mqGqxmwyOLqcFdzYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYW"
    "WVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxl"
    "YJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHFVQYWWVxlYJHF"
    "VQYWWVxlYJHV3lUIFlndXaVgkdXcVQwWWb1d5WCR1dpVEBZZnV0lYZHV2FUUFll9XWVhkdXWVRgWWV1dpWGR1dRVHBZZPV3lYZHV"
    "0tUKsMjq6GoNWGQ1dLUKLLL6uVoHFlntXK0Ei6xurtaC1V5WN1erwWouq52r9WC1ltXP1YqwGstq6GpNWG1ldXS1Kqymslq6WhdW"
    "S1k9Xa0Mq6Gspq7WhtVOVldXq8NqJqutq2n3Ye2/eDIn+92+77bkVO459qqrqy1gnYqsaQVYU1dX60+FpzMbblULV5vA6i2rh6tt"
    "YHWW1cTVRrD6yuriaitYXWW1cbUZrJ6y+rjaDlZHWY1cbQirn6xOrraE1U1WK1ebwuolq5erbWF1ktXM1caw+sjq5mprWF1ktXO1"
    "Oawesvq52h5WB1kNXZ0ArMuX1dHV4avTenTtVF7OiCWwJLAElsCSwBJYAksCS2AJLAksgSWwJLAElsCSwBJYAksCS2AJLAksgSWw"
    "JLAElsCSwBJYAksCS2AJLAksgSWwJLCUanftHMiIJbAElgSWwBJYElgCS2BJYAksgSWBJbAElgSWwBJYElgCS2BJYAksgSWBJbAE"
    "lgSWwBJYElgCS2BJYAksgSWBJbAElgSWwBJYElgCS2BJYAksgSWBJbAElgSWwBJYElgCS2BJYAksgSWBJbAElgSWwBJYElgCS2BJ"
    "YAksgSWBJbAElgSWwBJYElgCS2BJYAksgSWwnAKBJbAElgSWwBJYElgCS2BJYAksgSWBJbAElgSWwBJYElgCS2BJYAksgSWBJbAE"
    "lgSWwBJYElgCS2BJYOlU2jkFN7t2Ko1YAktgSWAJLIElgSWwBJYElsASWBJYAktgSWAJLIElgSWwBJYElsASWBJYAktgSWAJLIEl"
    "gSWwBJYElsASWBJYAktgSY/1qw/bf4frt88Xf8Zv/nn4v/3fH/5yuhdkwA+5ev3EiMXVnf71bMao8Off7zv87qf3YHF1obKKK7Iu"
    "ERZXFyqruCLr8mBxdbGyiiuyLg0WVxcsq7gi67JgcXXRsoorsi4JFlcXLqu4IutyYHF18bKKK7IuBRZXDWRVW1dXa/zWV21lVVtX"
    "r9f4sT+0lVVtXT1Z49fu2soqrsi6AFjdXPWVVVyRdfawOrrqKqu4IuvMYXV11VNWcUXWWcPq7KqjrOKKrDOG1d1VP1nFFVlnC4ur"
    "frKKK7LOFBZXHWUVV2SdJSyuesoqrsg6Q1hcdZVVXJF1drC46iuruCLrzGBx1VlWcUXWWcHiqres4oqsM4LFVXdZxRVZZwOLK7KK"
    "K7LenwcsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKK"
    "rAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQs"
    "rshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrAQsrshKwOKKrBmyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKy"
    "iiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKy"
    "iiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKyiiuyErKKK7ISsoorshKy"
    "iiuyErKKK7ISsoorshKyiiuyErKKK7ISsnYvX5yCq6d/+271i/D9nmPXSy7qnmMfVv9V129O44LuplP4GpuMV5cJ61T+a1NtXZkN"
    "o7NhcUVWQlZxRVZCVnFFVkJWcUVWQlZxRVZCVnFFVkJWcUVWQlZxRVZCVnFFVkJWcUVWQlZxRVZCVm3l6ulbrlaQ9XIrWbWRq6tX"
    "37nuK8j6casxqzZyZR688NmwuCIrIau4Iishq7giKyGruCIrIau4Iisha9fX1YW+TLG39d+w2LV11QrW+rKqrSuzYXQ2LK7ISsgq"
    "rshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgq"
    "rshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgqrshKyCquyErIKq7ISsgqrpSQVVwpIau4UkJWcaWE"
    "rOJKCVnFlRKyiislZBVXSsgqrpSQVVwpIau4UkJWcaWErOJKCVnFlRKyds/+0dVVq7105jRi351n/wcqhcl2kEV9zgAAAABJRU5E"
    "rkJggg=="
    ),
    "au": (
    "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"
    "YII="
    ),
}


def flag_code(subject):
    s = str(subject).casefold()
    if not re.search(r"\b(flag|union jack)\b", s):
        return None
    if re.search(r"\b(uk|united kingdom|union jack|british)\b", s) and "australi" not in s:
        return "gb"
    if re.search(r"\b(australia|australian)\b", s):
        return "au"
    return None


def render_flag(code, size=(1080, 960), variant=0):
    """Keep the flag silhouette and colors intact, with restrained directional lighting."""
    w, h = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    x, y = xx / w, yy / h
    spotlight = np.exp(-(((x - .32) / .64) ** 2 + ((y - .28) / .56) ** 2) * 2)
    falloff = np.exp(-(((x - .75) / .85) ** 2 + ((y - .75) / .8) ** 2) * 2)
    bg = np.stack([12 + 19*spotlight + 5*falloff,
                   19 + 29*spotlight + 8*falloff,
                   30 + 39*spotlight + 12*falloff], axis=-1)
    canvas = Image.fromarray(np.uint8(np.clip(bg, 0, 255)), "RGB").convert("RGBA")
    with Image.open(io.BytesIO(base64.b64decode(FLAGS[code]))) as source:
        flag = source.convert("RGB")
    fw = round(w * .90)
    fh = round(fw * flag.height / flag.width)
    flag = flag.resize((fw, fh), Image.Resampling.LANCZOS)
    fy, fx = np.mgrid[0:fh, 0:fw].astype(np.float32)
    u, v = fx / fw, fy / fh
    # Low-amplitude lighting preserves the actual geometry and color blocks.
    light = (0.96 + .055*np.sin(2*np.pi*(u*1.55 + v*.18 + variant*.07))
             + .025*np.cos(2*np.pi*(u*3.1 - v*.22)))
    rgb = np.asarray(flag, dtype=np.float32) * light[..., None]
    flag = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)), "RGB").convert("RGBA")
    flag = flag.rotate(2 if variant == 0 else -2, Image.Resampling.BICUBIC, expand=True)
    x0, y0 = (w - flag.width)//2, (h - flag.height)//2
    shadow = Image.new("RGBA", size)
    shadow.paste((0, 0, 0, 190), (x0 + 12, y0 + 24, x0 + flag.width + 12, y0 + flag.height + 24),
                 flag.getchannel("A"))
    canvas = Image.alpha_composite(canvas, shadow.filter(ImageFilter.GaussianBlur(22)))
    canvas.alpha_composite(flag, (x0, y0))
    return canvas.convert("RGB")
