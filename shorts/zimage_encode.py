"""Run with python -m shorts.zimage_encode prompts.json output.pt."""
import gc
import json
import resource
import sys
import time
from pathlib import Path


REPO = "Tongyi-MAI/Z-Image-Turbo"


def _load_model(torch, tokenizer, quantized):
    from transformers import BitsAndBytesConfig, Qwen3Model

    options = dict(device_map={"": "cpu"}, torch_dtype=torch.float32)
    if quantized:
        config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_use_double_quant=True,
        )
        options["quantization_config"] = config
    else:
        # CPU fallback: avoid bitsandbytes and its external NF4 kernel dependency.
        options["torch_dtype"] = torch.bfloat16
    return Qwen3Model.from_pretrained(
        REPO, subfolder="text_encoder", **options
    ).eval()


def _encode_with_model(torch, tokenizer, model, prompts, output, mode, layer_count):
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline(
        scheduler=None, vae=None, transformer=None,
        tokenizer=tokenizer, text_encoder=model,
    )
    embeddings = []
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            start = time.monotonic()
            positive, _ = pipe.encode_prompt(
                prompt=[prompt], device=torch.device("cpu"),
                do_classifier_free_guidance=False, max_sequence_length=512,
            )
            embeddings.append(positive[0].detach().cpu().clone())
            from .progress import audit
            audit(
                "encoder_result",
                stage=f"scene_{index + 1}" if index < 6 else "thumbnail",
                seconds=round(time.monotonic() - start, 3),
                tokens=len(positive[0]),
                encoder=mode,
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
            print(json.dumps({
                "stage": "05_text_encoder",
                "mode": mode,
                "index": index + 1,
                "total": len(prompts),
                "seconds": round(time.monotonic() - start, 2),
                "tokens": len(positive[0]),
                "nf4_layers": layer_count,
            }), flush=True)
    torch.save(embeddings, output)


def encode(prompts, output):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
    model = None
    try:
        # Prefer CPU NF4; kernels>=0.13 supplies the Hugging Face CPU kernel path.
        import bitsandbytes as bnb
        model = _load_model(torch, tokenizer, quantized=True)
        layers = [
            module for module in model.modules()
            if isinstance(module, bnb.nn.Linear4bit)
        ]
        if not layers or any(layer.weight.quant_state is None for layer in layers):
            raise RuntimeError("CPU NF4 weights were not initialized")
        _encode_with_model(torch, tokenizer, model, prompts, output, "CPU NF4", len(layers))
        return
    except Exception as exc:
        print(
            f"WARN | CPU NF4 unavailable ({type(exc).__name__}); retrying with PyTorch BF16",
            flush=True,
        )
        if Path(output).exists():
            Path(output).unlink()
        if model is not None:
            del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Fallback runs the same CPU text encoder without bitsandbytes/NF4 kernels.
    model = _load_model(torch, tokenizer, quantized=False)
    try:
        _encode_with_model(torch, tokenizer, model, prompts, output, "CPU BF16", 0)
    finally:
        del model
        gc.collect()


if __name__ == "__main__":
    prompts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError("Expected JSON array of prompt strings")
    encode(prompts, sys.argv[2])
