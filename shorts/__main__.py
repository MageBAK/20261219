import json
from pathlib import Path

from .collect import collect
from .images import generate_images
from .plan import make_plan
from .render import render


def main():
    output = Path("output")
    output.mkdir(exist_ok=True)
    metadata = collect()
    narration, plan = make_plan(metadata)
    (output / "plan.json").write_text(json.dumps({"source": metadata, "narration": narration,
        "plan": plan}, ensure_ascii=False, indent=2), encoding="utf-8")
    generate_images(plan, output / "images", metadata.get("category_id"))
    render(narration, plan, output / "images", output)
    print("Created output/short.mp4 and output/thumbnail.png")


if __name__ == "__main__":
    main()
