"""Synthesize speech and recover word timestamps from eSpeak NG events."""
import bisect
import ctypes as C
import ctypes.util
import json
from pathlib import Path
import re
import wave

from .progress import log

FUNCTION_WORDS = frozenset("a an the to of in on at by for from with and or but as if is it".split())


class EventId(C.Union):
    _fields_ = [("number", C.c_int), ("name", C.c_char_p), ("string", C.c_char * 8)]


class Event(C.Structure):
    _fields_ = [("type", C.c_int), ("identifier", C.c_uint),
                ("text_position", C.c_int), ("length", C.c_int),
                ("audio_position", C.c_int), ("sample", C.c_int),
                ("user_data", C.c_void_p), ("id", EventId)]


Callback = C.CFUNCTYPE(C.c_int, C.POINTER(C.c_short), C.c_int, C.POINTER(Event))


def word_times(text, events, duration):
    """Map eSpeak character positions to whitespace words, interpolating gaps."""
    matches = list(re.finditer(r"\S+", text))
    if not matches:
        return []
    starts = [m.start() for m in matches]
    anchors = {}
    for position, seconds in events:
        i = bisect.bisect_right(starts, position - 1) - 1
        if 0 <= i < len(matches) and position - 1 < matches[i].end():
            anchors.setdefault(i, max(0, min(duration, seconds)))
    anchors.setdefault(0, 0.0)
    anchors[len(matches)] = duration
    keys = sorted(anchors)
    times = [0.0] * (len(matches) + 1)
    previous = 0.0
    for a, b in zip(keys, keys[1:]):
        start = max(previous, anchors[a])
        end = max(start, anchors[b])
        for i in range(a, b + 1):
            times[i] = start + (end-start) * (i-a) / (b-a)
        previous = end
    return [{"text": m.group(), "start": times[i], "end": times[i+1]}
            for i, m in enumerate(matches)]


def normalized(word):
    return "".join(c for c in word.casefold() if c.isalnum())


def merge_functions(words):
    """Attach short function words to the next word, preserving every word."""
    result, pending = [], []
    for word in words:
        pending.append(word)
        if normalized(word["text"]) in FUNCTION_WORDS:
            continue
        result.append({"text": " ".join(w["text"] for w in pending),
                       "start": pending[0]["start"], "end": pending[-1]["end"]})
        pending = []
    if pending:
        if result:
            result[-1]["text"] += " " + " ".join(w["text"] for w in pending)
            result[-1]["end"] = pending[-1]["end"]
        else:
            result.append({"text": " ".join(w["text"] for w in pending),
                           "start": pending[0]["start"], "end": pending[-1]["end"]})
    return result


VOICE_BY_CATEGORY = {
    "1": "en-us+f2", "2": "en-us+m2", "10": "en-us+f3",
    "15": "en-us+f2", "17": "en-us+m3", "19": "en-us+f3",
    "20": "en-us+m2", "22": "en-us+f2", "23": "en-us+m3",
    "24": "en-us+f3", "25": "en-us+m2", "26": "en-us+f2",
    "27": "en-us+m3", "28": "en-us+f3", "29": "en-us+f2",
}


def scene_segments(text, count=6):
    """Split spoken words into ordered, near-equal sections at nearby punctuation."""
    words = str(text or "").split()
    if not words:
        return [{"text": "", "word_start": 0, "word_end": 0} for _ in range(count)]
    cuts = [0]
    for i in range(1, count):
        target = round(len(words) * i / count)
        if len(words) < count:
            cut = min(len(words), target)
        else:
            low = max(cuts[-1] + 1, target - max(1, len(words) // (count * 3)))
            high = min(len(words) - (count - i), target + max(1, len(words) // (count * 3)))
            options = list(range(low, high + 1))
            cut = min(options, key=lambda n: (abs(n - target) - (2 if re.search(r"[.!?;,:]$", words[n-1]) else 0), abs(n - target))) if options else target
        cuts.append(cut)
    cuts.append(len(words))
    return [{"text": " ".join(words[a:b]), "word_start": a, "word_end": b}
            for a, b in zip(cuts, cuts[1:])]


def scene_frame_counts(text, words, duration, fps, total_seconds=30, count=6):
    """Convert the same word boundaries to frames on the fitted audio timeline."""
    total = round(total_seconds * fps)
    segments = scene_segments(text, count)
    cuts = [0]
    for i, segment in enumerate(segments[1:], 1):
        index = segment["word_start"]
        if duration > 0 and 0 < index < len(words):
            frame = round(words[index]["start"] / duration * total)
        else:
            frame = round(total * i / count)
        cuts.append(max(cuts[-1] + 1, min(total - (count - i), frame)))
    cuts.append(total)
    return [b-a for a, b in zip(cuts, cuts[1:])]


def synthesize(text, output, category=None):
    library = C.util.find_library("espeak-ng")
    if not library:
        raise RuntimeError("libespeak-ng is required for timed speech")
    lib = C.CDLL(library)
    lib.espeak_Initialize.argtypes = [C.c_int, C.c_int, C.c_char_p, C.c_int]
    lib.espeak_SetSynthCallback.argtypes = [Callback]
    lib.espeak_SetVoiceByName.argtypes = [C.c_char_p]
    lib.espeak_SetParameter.argtypes = [C.c_int, C.c_int, C.c_int]
    lib.espeak_Synth.argtypes = [C.c_void_p, C.c_size_t, C.c_uint, C.c_int,
                                 C.c_uint, C.c_uint, C.c_void_p, C.c_void_p]
    rate = lib.espeak_Initialize(2, 0, None, 0x8000)
    if rate <= 0:
        raise RuntimeError("Could not initialize eSpeak NG")
    samples, events = [], []

    @Callback
    def receive(wav, count, event):
        if wav and count > 0:
            samples.append(C.string_at(wav, count * 2))
        if event:
            i = 0
            while event[i].type:
                item = event[i]
                if item.type == 1:
                    events.append((item.text_position, item.audio_position / 1000))
                i += 1
        return 0

    try:
        voice = VOICE_BY_CATEGORY.get(str(category), "en-us")
        if lib.espeak_SetVoiceByName(voice.encode("ascii")) != 0:
            log(f"WARNING | voice {voice} unavailable | falling back to en-us")
            voice = "en-us"
            if lib.espeak_SetVoiceByName(b"en-us") != 0:
                raise RuntimeError("Could not select en-us")
        log(f"VOICE | eSpeak NG | category={category} | {voice} | 175 WPM / pitch 55")
        lib.espeak_SetParameter(1, 175, 0)
        lib.espeak_SetParameter(3, 55, 0)
        lib.espeak_SetParameter(4, 65, 0)
        lib.espeak_SetSynthCallback(receive)
        encoded = text.encode("utf-8")
        buffer = C.create_string_buffer(encoded)
        if lib.espeak_Synth(buffer, len(encoded)+1, 0, 1, 0, 1 | 0x1000, None, None) != 0:
            raise RuntimeError("eSpeak synthesis failed")
    finally:
        lib.espeak_Terminate()
    pcm = b"".join(samples)
    if not pcm:
        raise RuntimeError("eSpeak returned empty audio")
    with wave.open(str(output), "wb") as audio:
        audio.setnchannels(1)
        audio.setsampwidth(2)
        audio.setframerate(rate)
        audio.writeframes(pcm)
    duration = len(pcm) / (2 * rate)
    return word_times(text, events, duration), duration


def prepare_speech(narration, output, category=None):
    """Persist speech and word timestamps before image/video rendering."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    wav = output / "speech.wav"
    timing = output / "speech_timing.json"
    if wav.exists() and timing.exists():
        try:
            data = json.loads(timing.read_text(encoding="utf-8"))
            if (data.get("voice_version") == "piper-v1" and data["narration"] == narration
                    and str(data["category"]) == str(category)):
                return wav, data["words"], float(data["duration"])
        except (OSError, ValueError, KeyError, TypeError):
            pass
    from .piper_voice import synthesize_piper
    log("AUDIO | synthesizing neural English speech")
    engine = "piper"
    try:
        words, duration = synthesize_piper(narration, wav, category)
    except Exception as piper_error:
        log(f"WARN | Piper unavailable | {type(piper_error).__name__}: {str(piper_error)[:180]} | using eSpeak")
        engine = "espeak"
        try:
            words, duration = synthesize(narration, wav, category)
        except Exception as exc:
            engine = "silent"
            log(f"WARN | eSpeak unavailable | {type(exc).__name__}; using silent timing")
            duration = 60.0
            with wave.open(str(wav), "wb") as audio:
                audio.setnchannels(1)
                audio.setsampwidth(2)
                audio.setframerate(22050)
                audio.writeframes(b"\x00\x00" * (22050 * int(duration)))
            words = word_times(narration, [], duration)
    timing.write_text(json.dumps({"voice_version": "piper-v1", "engine": engine, "narration": narration, "category": category,
                                  "duration": duration, "words": words},
                                 ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"AUDIO | ready | {duration:.2f}s | {len(words)} words")
    return wav, words, duration
