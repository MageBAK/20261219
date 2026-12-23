"""Run with python -m shorts.zimage_encode prompts.json output.pt."""
import json
import resource
import sys
import time
from pathlib import Path


def encode(prompts, output):
    import torch
    import bitsandbytes as bnb
    from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3Model
    from diffusers import ZImagePipeline

    repo = "Tongyi-MAI/Z-Image-Turbo"
    tokenizer = AutoTokenizer.from_pretrained(repo, subfolder="tokenizer")
    config = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                               bnb_4bit_compute_dtype=torch.float32,
                               bnb_4bit_use_double_quant=True)
    model = Qwen3Model.from_pretrained(
        repo, subfolder="text_encoder", device_map={"": "cpu"},
        torch_dtype=torch.float32, quantization_config=config).eval()
    layers = [m for m in model.modules() if isinstance(m, bnb.nn.Linear4bit)]
    if not layers or any(m.weight.quant_state is None for m in layers):
        raise RuntimeError("CPU NF4 weights were not initialized")
    pipe = ZImagePipeline(scheduler=None, vae=None, transformer=None,
                          tokenizer=tokenizer, text_encoder=model)
    embeddings = []
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            start = time.monotonic()
            positive, _ = pipe.encode_prompt(
                prompt=[prompt], device=torch.device("cpu"),
                do_classifier_free_guidance=False, max_sequence_length=512)
            embeddings.append(positive[0].detach().cpu().clone())
            from .progress import audit
            audit("encoder_result", stage=f"scene_{index+1}" if index < 6 else "thumbnail",
                  seconds=round(time.monotonic()-start, 3), tokens=len(positive[0]),
                  peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
            print(json.dumps(dict(stage="05_text_encoder", index=index,
                                  seconds=time.monotonic()-start,
                                  tokens=len(positive[0]), nf4_layers=len(layers),
                                  peak_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)),
                  flush=True)
    torch.save(embeddings, output)


if __name__ == "__main__":
    prompts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
        raise ValueError("Expected JSON array of prompt strings")
    encode(prompts, sys.argv[2])
