"""Classify thumbnail rendering style without reusing its composition."""
import re
from functools import lru_cache
from .progress import log, timed

MODEL = "openai/clip-vit-base-patch32"
REVISION = "be35e1cf6ab51bb4daa2b1db53e9f543d4544b47"
STYLES = (
    "stylized 3D Roblox video game render, blocky geometry and glossy game graphics",
    "stylized 3D video game render, blocky geometry and glossy game graphics",
    "stylized 3D animated cartoon render, expressive characters, polished colorful lighting",
    "Japanese anime illustration, vivid cel shading and clean line art",
    "2D cartoon illustration, bold outlines and flat colors",
    "photorealistic live action photography, natural skin and realistic lighting",
    "realistic 3D video game cinematic render, detailed environments",
    "pixel art video game graphics, visible square pixels",
    "graphic design illustration, vector shapes and clean typography",
    "documentary photography, natural textures and candid lighting",
    "scientific illustration, precise explanatory drawing and clean detail",
    "watercolor painting, soft washes and textured paper",
    "oil painting, expressive brushwork and rich colors",
    "clay stop motion animation, tactile sculpted materials",
    "technical diagram, clean schematic illustration",
)


@lru_cache(maxsize=1)
def classifier():
    import torch
    from transformers import CLIPModel, CLIPProcessor
    torch.set_num_threads(2)
    processor = CLIPProcessor.from_pretrained(MODEL, revision=REVISION)
    model = CLIPModel.from_pretrained(MODEL, revision=REVISION, use_safetensors=True).eval()
    return processor, model


def style_cue(image, source):
    if image is not None:
        try:
            import torch
            with timed("clip_load"):
                processor, model = classifier()
            with timed("clip_infer"):
                inputs = processor(text=["a thumbnail in " + s for s in STYLES],
                               images=image, return_tensors="pt", padding=True)
                with torch.inference_mode():
                    scores = model(**inputs).logits_per_image[0].softmax(dim=0)
            index = int(scores.argmax())
            log(f"STYLE | {STYLES[index]} | score={float(scores[index]):.3f}")
            context = " ".join(str(source.get(k) or "") for k in ("title", "description"))
            if re.search(r"\broblox\b", context, re.I) and index in (0, 1, 2, 3, 5):
                log("STYLE | Roblox source context disambiguates 3D classification")
                return STYLES[0]
            return STYLES[index]
        except Exception as exc:
            log(f"WARN | style classifier unavailable | {type(exc).__name__} | {str(exc)[:250]}")
    return None
