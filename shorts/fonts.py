"""Install the category fonts for local and Actions rendering."""
from pathlib import Path
from urllib.request import urlretrieve

FONT_DIR = Path.home() / ".cache" / "shorts-fonts-v2"
RAW = "https://raw.githubusercontent.com/"
P = "orioncactus/pretendard/main/packages/pretendard/dist/public/static/"
W = "wanteddev/wanted-sans/main/packages/wanted-sans/fonts/ttf/"
URLS = {
    "Pretendard Medium": P + "Pretendard-Medium.otf",
    "Pretendard Regular": P + "Pretendard-Regular.otf",
    "Pretendard SemiBold": P + "Pretendard-SemiBold.otf",
    "Gmarket Sans Bold": "fonts-archive/GmarketSans/main/GmarketSansBold.otf",
    "Wanted Sans Bold": W + "WantedSans-Bold.ttf",
    "D2Coding Bold": "naver/d2-coding-font/master/fonts/ttf/D2Coding-Bold.ttf",
    "Noto Serif KR SemiBold": "google/fonts/main/ofl/notoserifkr/NotoSerifKR%5Bwght%5D.ttf",
}


def font_path(name):
    matches = list(FONT_DIR.glob(name.replace(" ", "_") + ".*"))
    if not matches:
        raise FileNotFoundError(f"Missing {name}; run python -m shorts.fonts")
    return matches[0]


def family_alias(name):
    return "Shorts" + "".join(c for c in name if c.isalnum())


def main():
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont

    FONT_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        suffix = ".otf" if url.endswith(".otf") else ".ttf"
        path = FONT_DIR / (name.replace(" ", "_") + suffix)
        if path.exists():
            continue
        temp = path.with_suffix(suffix + ".tmp")
        try:
            urlretrieve(RAW + url, temp)
            font = TTFont(temp)
            if name == "Noto Serif KR SemiBold":
                font = instantiateVariableFont(font, {"wght": 600}, inplace=True)
            # Give every selected weight a distinct family for libass/fontconfig.
            alias = family_alias(name)
            names = font["name"]
            replacements = {1: alias, 2: "Regular", 4: alias, 6: alias,
                            16: alias, 17: "Regular", 21: alias, 22: "Regular"}
            for record in names.names:
                if record.nameID in replacements:
                    record.string = replacements[record.nameID].encode(record.getEncoding())
            for name_id, value in replacements.items():
                names.setName(value, name_id, 3, 1, 0x409)
            font.save(path)
            font.close()
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
