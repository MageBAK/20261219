"""Run with python -m shorts.zimage_encode prompts.json output.pt."""
import gc
import json
import resource
import sys
import time
from pathlib import Path


REPO = "Tongyi-MAI/Z-Image-Turbo"
MAX_SEQUENCE_LENGTH = 512


def _load_model(torch, tokenizer):
    from transformers import Qwen3Model

    return Qwen3Model.from_pretrained(
        REPO,
        subfolder="text_encoder",
        device_map={"": "cpu"},
        torch_dtype=torch.bfloat16,
    ).eval()


def _encode_with_model(torch, tokenizer, model, prompts, output):
    from diffusers import ZImagePipeline

    pipe = ZImagePipeline(
        scheduler=None, vae=None, transformer=None,
        tokenizer=tokenizer, text_encoder=model,
    )
    embeddings = []
    with torch.inference_mode():
        for index, prompt in enumerate(prompts):
            start = time.monotonic()
            input_tokens = len(tokenizer(
                prompt, add_special_tokens=True, truncation=False, verbose=False
            )["input_ids"])
            if input_tokens > MAX_SEQUENCE_LENGTH:
                raise ValueError(
                    f"Prompt {index + 1} has {input_tokens} tokens; "
                    f"the image encoder limit is {MAX_SEQUENCE_LENGTH}. Refusing silent truncation."
                )
            positive, _ = pipe.encode_prompt(
                prompt=[prompt], device=torch.device("cpu"),
                do_classifier_free_guidance=False,
                max_sequence_length=MAX_SEQUENCE_LENGTH,
            )
            embeddings.append(positive[0].detach().cpu().clone())
            encoded_tokens = len(positive[0])
            token_overflow = False
            from .progress import audit
            audit(
                "encoder_result",
                stage=f"scene_{index + 1}" if index < 6 else "thumbnail",
                seconds=round(time.monotonic() - start, 3),
                input_tokens=input_tokens,
                encoded_tokens=encoded_tokens,
                token_limit=MAX_SEQUENCE_LENGTH,
                over_limit=token_overflow,
                encoder="CPU BF16",
                peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            )
            print(json.dumps({
                "stage": "05_text_encoder",
                "mode": "CPU BF16",
                "index": index + 1,
                "total": len(prompts),
                "seconds": round(time.monotonic() - start, 2),
                "input_tokens": input_tokens,
                "encoded_tokens": encoded_tokens,
                "token_limit": MAX_SEQUENCE_LENGTH,
                "over_limit": token_overflow,
                "nf4_layers": 0,
            }), flush=True)
    torch.save(embeddings, output)


def encode(prompts, output):
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(REPO, subfolder="tokenizer")
    model = _load_model(torch, tokenizer)
    try:
        _encode_with_model(torch, tokenizer, model, prompts, output)
    finally:
        del model
        gc.collect()


if __name__ == "__main__":
    prompts = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    if not isinstance(prompts, list) or not all(isinstance(prompt, str) for prompt in prompts):
        raise ValueError("Expected JSON array of prompt strings")
    encode(prompts, sys.argv[2])
