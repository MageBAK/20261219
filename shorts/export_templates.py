"""Export the English category registry to a spreadsheet-compatible CSV."""
import argparse
import csv
from pathlib import Path
from .styles import TEMPLATES


def export(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["category_id", "name", "mode", "font", "thumbnail", "background", "color", "hook", "tag"]
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for category, spec in TEMPLATES.items():
            writer.writerow({"category_id": category, **{k: spec[k] for k in fields[1:]}})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("path", nargs="?", default="output/category_templates_en.csv")
    export(parser.parse_args().path)
