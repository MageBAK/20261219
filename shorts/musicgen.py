"""Generate an instrumental bed with cached MusicGen Small."""
import sys
import wave

from .progress import log, activity

MODEL = "facebook/musicgen-small"
FILES = ["config.json", "generation_config.json", "preprocessor_config.json",
         "model.safetensors", "special_tokens_map.json", "tokenizer.json",
         "tokenizer_config.json", "spiece.model"]


def download():
    from huggingface_hub import snapshot_download
    log(f"DOWNLOAD | MusicGen Small | {MODEL}")
    path = snapshot_download(MODEL, allow_patterns=FILES)
    log(f"READY | MusicGen Small | {path}")


def generate_music(path, category, duration=30):
    import numpy as np
    import torch
    from transformers import AutoProcessor, MusicgenForConditionalGeneration

    torch.set_num_threads(4)
    torch.set_num_interop_threads(4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    moods = {
        "1": "warm cinematic ambient strings and soft piano",
        "2": "subtle modern electronic pulse and muted bass",
        "10": "light melodic lo-fi instrumental groove",
        "15": "playful gentle marimba and acoustic plucks",
        "17": "energetic rhythmic cinematic percussion and synth",
        "19": "warm travel documentary acoustic guitar",
        "20": "subtle atmospheric electronic game soundtrack",
        "22": "gentle mellow acoustic background music",
        "23": "light playful pizzicato and bouncy bass",
        "24": "upbeat polished pop instrumental",
        "25": "restrained news documentary ambient pulse",
        "26": "bright gentle upbeat acoustic rhythm",
        "27": "soft thoughtful marimba and piano",
        "28": "clean futuristic synth arpeggios",
        "29": "warm reflective documentary piano and strings",
    }
    prompt = moods.get(str(category), "soft cinematic ambient instrumental")
    prompt += (", instrumental only, no vocals, no lyrics, no spoken words, no lead voice, "
                "soft unobtrusive background under clear narration, restrained dynamics, "
                "no sudden drops, no harsh percussion, no abrupt transitions")
    log(f"MUSIC | loading MusicGen Small | device={device}")
    processor = AutoProcessor.from_pretrained(MODEL, local_files_only=True)
    model = MusicgenForConditionalGeneration.from_pretrained(
        MODEL, local_files_only=True, use_safetensors=True).to(device).eval()
    inputs = processor(text=[prompt], padding=True, return_tensors="pt").to(device)
    tokens = 1200 if duration >= 45 else 600
    with activity(f"MusicGen / generating {tokens} tokens"):
        with torch.inference_mode():
            audio = model.generate(**inputs, do_sample=True, guidance_scale=3.0, max_new_tokens=tokens)
    rate = model.config.audio_encoder.sampling_rate
    samples = audio[0].mean(dim=0).float().cpu().numpy()
    del audio, model, inputs
    if samples.size == 0:
        raise RuntimeError("MusicGen returned empty audio")
    # Crossfade the short generated passage when extending it to the video length.
    target = int(duration * rate)
    cross = min(int(rate * 0.5), len(samples) // 4)
    bed = samples
    while len(bed) < target and cross > 0:
        fade = np.linspace(0, 1, cross, dtype=np.float32)
        overlap = bed[-cross:] * (1 - fade) + samples[:cross] * fade
        bed = np.concatenate((bed[:-cross], overlap, samples[cross:]))
    bed = np.pad(bed[:target], (0, max(0, target - len(bed))))[:target]
    rms = float(np.sqrt(np.mean(bed ** 2)))
    if rms > 0:
        bed = bed * min(0.11 / rms, 0.80 / max(float(np.max(np.abs(bed))), 1e-6))
    fade_in, fade_out = min(int(rate * 0.8), target), min(int(rate * 1.5), target)
    bed[:fade_in] *= np.linspace(0, 1, fade_in)
    bed[-fade_out:] *= np.linspace(1, 0, fade_out)
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes((np.clip(bed, -1, 1) * 32767).astype("<i2").tobytes())
    log(f"MUSIC | ready | {duration}s / {rate} Hz")


if __name__ == "__main__" and sys.argv[1:] == ["download"]:
    download()
