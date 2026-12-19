"""Install the category fonts for local and Actions rendering."""
from pathlib import Path
from urllib.request import urlretrieve

FONT_DIR = Path.home() / ".cache" / "shorts-fonts"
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


def main():
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    for name, url in URLS.items():
        suffix = ".otf" if url.endswith(".otf") else ".ttf"
        path = FONT_DIR / (name.replace(" ", "_") + suffix)
        if not path.exists():
            temp = path.with_suffix(suffix + ".tmp")
            urlretrieve(RAW + url, temp)
            if name == "Noto Serif KR SemiBold":
                from fontTools.ttLib import TTFont
                from fontTools.varLib.instancer import instantiateVariableFont
                font = instantiateVariableFont(TTFont(temp), {"wght": 600}, inplace=True)
                font.save(path)
                temp.unlink()
            else:
                temp.replace(path)


if __name__ == "__main__":
    main()
