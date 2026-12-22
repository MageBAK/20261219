"""Install and instantiate English caption fonts from Google Fonts."""
from pathlib import Path
from urllib.request import urlretrieve
from .progress import log

FONT_DIR = Path.home() / ".cache" / "shorts-english-fonts-v1"
RAW = "https://raw.githubusercontent.com/google/fonts/main/ofl/"
FONTS = {
    "Montserrat Black": ("montserrat/Montserrat%5Bwght%5D.ttf", 900),
    "Anton": ("anton/Anton-Regular.ttf", None),
    "Inter Medium": ("inter/Inter%5Bopsz,wght%5D.ttf", 500),
    "Inter SemiBold": ("inter/Inter%5Bopsz,wght%5D.ttf", 600),
    "Barlow Condensed ExtraBold": ("barlowcondensed/BarlowCondensed-ExtraBold.ttf", None),
    "JetBrains Mono Bold": ("jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf", 700),
    "JetBrains Mono Medium": ("jetbrainsmono/JetBrainsMono%5Bwght%5D.ttf", 500),
    "Space Mono Bold": ("spacemono/SpaceMono-Bold.ttf", None),
    "Source Serif 4 SemiBold": ("sourceserif4/SourceSerif4%5Bopsz,wght%5D.ttf", 600),
}


def family_alias(name):
    return "Shorts" + "".join(c for c in name if c.isalnum())


def font_path(name):
    path = FONT_DIR / (family_alias(name) + ".ttf")
    if not path.exists():
        log(f"WARNING | missing font {name}; using DejaVu Sans")
        return Path("DejaVuSans-Bold.ttf")
    return path


def main(only=None):
    from fontTools.ttLib import TTFont
    from fontTools.varLib.instancer import instantiateVariableFont
    FONT_DIR.mkdir(parents=True, exist_ok=True)
    for name, (url, weight) in FONTS.items():
        if only and name not in only:
            continue
        path = FONT_DIR / (family_alias(name) + ".ttf")
        if path.exists():
            log(f"FONT | cached | {name}")
            continue
        temp = path.with_suffix(".tmp")
        log(f"FONT | downloading and preparing | {name}")
        try:
            if name == "Montserrat Black":
                import hashlib
                from urllib.request import urlopen
                pinned = RAW.replace("/main/", "/ba5b6e57f9ba58c967fbe54dafb5eaa12fcc77c9/")
                with urlopen(pinned + url, timeout=25) as response:
                    data = response.read()
                if hashlib.sha256(data).hexdigest() != "0f7b311b2f3279e4eef9b2f968bcdbab6e28f4daeb1f049f4f278a902bcd82f7":
                    raise ValueError("Unexpected Montserrat font")
                temp.write_bytes(data)
            else:
                urlretrieve(RAW + url, temp)
            font = TTFont(temp)
            if "fvar" in font:
                axes = {axis.axisTag: axis.defaultValue for axis in font["fvar"].axes}
                if weight is not None:
                    axes["wght"] = weight
                font = instantiateVariableFont(font, axes, inplace=True)
            alias = family_alias(name)
            names = font["name"]
            replacements = {1: alias, 2: "Regular", 4: alias, 6: alias,
                            16: alias, 17: "Regular", 21: alias, 22: "Regular"}
            for record in names.names:
                if record.nameID in replacements:
                    record.string = replacements[record.nameID].encode(record.getEncoding())
            for key, value in replacements.items():
                names.setName(value, key, 3, 1, 0x409)
            font.save(path)
            font.close()
            log(f"FONT | ready | {name}")
        except Exception as exc:
            log(f"WARNING | font {name} unavailable | {type(exc).__name__}")
            path.unlink(missing_ok=True)
        finally:
            temp.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
