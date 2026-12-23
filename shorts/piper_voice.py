"""Local Piper neural speech and cached US English voice models."""
import gc
import json
import os
from pathlib import Path
import re
import shutil
import sys
import urllib.request
import wave

from .progress import log, quiet_output

VOICE_DIR = Path(os.environ.get("PIPER_VOICE_DIR", "~/.cache/shorts-piper-v1")).expanduser()
VOICES = ("bryce", "amy")
FEMALE_CATEGORIES = {"1", "10", "15", "19", "22", "24", "26", "28", "29"}
BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/main"


def voice_path(name):
    return VOICE_DIR / f"en_US-{name}-medium.onnx"


def download():
    VOICE_DIR.mkdir(parents=True, exist_ok=True)
    downloaded = 0
    for name in VOICES:
        for suffix in ("", ".json"):
            filename = voice_path(name).name + suffix
            target = VOICE_DIR / filename
            if target.exists() and target.stat().st_size > 100:
                continue
            url = f"{BASE_URL}/en/en_US/{name}/medium/{filename}"
            temporary = target.with_suffix(target.suffix + ".tmp")
            try:
                with urllib.request.urlopen(url, timeout=120) as response, temporary.open("wb") as out:
                    shutil.copyfileobj(response, out)
                if temporary.stat().st_size <= 100:
                    raise RuntimeError(f"Incomplete voice file: {filename}")
                if suffix:
                    json.loads(temporary.read_text(encoding="utf-8"))
                temporary.replace(target)
                downloaded += 1
            finally:
                temporary.unlink(missing_ok=True)
    if downloaded:
        log(f"VOICE | downloaded {downloaded} model assets")
    else:
        log("VOICE | model cache ready")


def synthesize_piper(text, output, category=None):
    from piper_tts import PiperVoice, SynthesisConfig
    from .timing import word_times

    name = "amy" if str(category) in FEMALE_CATEGORIES else "bryce"
    model = voice_path(name)
    config = Path(str(model) + ".json")
    if not model.exists() or not config.exists():
        raise FileNotFoundError(f"Piper voice not cached: {name}")
    log(f"ENGINE | loading | Piper TTS | en_US-{name}-medium")
    voice = None
    try:
        with quiet_output():
            voice = PiperVoice.load(str(model))
        settings = SynthesisConfig(length_scale=1.0, noise_scale=0.67, noise_w_scale=0.8,
                                   sentence_silence=0.0)
        log(f"VOICE | Piper / {name} | natural length scale 1.00 | final fit handled by FFmpeg")
        events = []
        cursor = 0.0
        with wave.open(str(output), "wb") as wav:
            initialized = False
            for match in re.finditer(r"[^.!?]+(?:[.!?]+|$)\\s*", text):
                sentence = match.group().strip()
                if not sentence:
                    continue
                chunks = list(voice.synthesize(sentence, syn_config=settings))
                if not chunks:
                    continue
                words = list(re.finditer(r"\\S+", sentence))
                seconds = 0.0
                for chunk in chunks:
                    if not initialized:
                        wav.setframerate(chunk.sample_rate)
                        wav.setsampwidth(chunk.sample_width)
                        wav.setnchannels(chunk.sample_channels)
                        initialized = True
                    wav.writeframes(chunk.audio_int16_bytes)
                    seconds += len(chunk.audio_int16_bytes) / (chunk.sample_rate * chunk.sample_width * chunk.sample_channels)
                weights = [max(1, len(re.sub(r"[^A-Za-z0-9]", "", w.group()))) ** 0.7 for w in words]
                total = sum(weights) or 1
                elapsed = 0.0
                for word, weight in zip(words, weights):
                    events.append((match.start() + word.start() + 1, cursor + seconds * elapsed / total))
                    elapsed += weight
                cursor += seconds
            if not initialized:
                raise RuntimeError("Piper returned no audio")
        return word_times(text, events, cursor), cursor
    finally:
        if voice is not None:
            del voice
        gc.collect()
        log("ENGINE | Piper released | synthesis stage complete")


if __name__ == "__main__" and sys.argv[1:] == ["download"]:
    download()
