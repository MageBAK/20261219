"""Synthesize speech and recover word timestamps from eSpeak NG events."""
import bisect
import gc
import ctypes as C
import ctypes.util
import json
import os
from pathlib import Path
import re
import subprocess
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


def boundary_cost(words, i):
    """Prefer a pause, then a new clause. Keep articles and dates together."""
    if i == len(words):
        return 0
    previous, following = words[i-1].rstrip('"”’'), normalized(words[i])
    if previous.endswith((".", "?", "!")):
        return 0
    if previous.endswith((",", ":", ";", "—")):
        return 1
    if normalized(previous) in FUNCTION_WORDS | {"this", "these", "your", "its", "their", "was", "has", "will"}:
        return 13
    if following in {"and", "but", "or", "when", "before", "after", "while", "as", "until", "because", "then"}:
        return 2
    if re.match(r"\d", following) and previous.isalpha():
        return 11
    return 6


def directed_segments(sentences):
    """Use the supplied shot boundaries even when a name contains punctuation."""
    segments, cursor = [], 0
    for line in sentences:
        end = cursor + len(line.split())
        segments.append({"text": line, "word_start": cursor, "word_end": end})
        cursor = end
    return segments


def scene_segments(text, count=6):
    """Choose all cuts together, favoring whole sentences and then clauses."""
    from functools import lru_cache
    words = str(text or "").split()
    n = len(words)
    # Match Piper sentence boundaries exactly for the standard one-sentence-per-shot story.
    stops = [i for i, word in enumerate(words, 1) if word.endswith((".", "?", "!"))]
    if len(stops) == count and stops[-1] == n:
        return [{"text": " ".join(words[a:b]), "word_start": a, "word_end": b}
                for a, b in zip([0] + stops, stops)]
    ideal = n / count
    minimum = min(3, n // count)

    @lru_cache(None)
    def split(a, left):
        if left == 1:
            return ((n - a - ideal) ** 2 * 0.12, [n])
        options = []
        for b in range(a + minimum, n - (left - 1) * minimum + 1):
            cost, rest = split(b, left - 1)
            penalty = boundary_cost(words, b) if 0 < b < n else 0
            options.append((cost + penalty + 0.12 * (b - a - ideal)**2, [b] + rest))
        return min(options)

    cuts = [0] + split(0, count)[1]
    return [{"text": " ".join(words[a:b]), "word_start": a, "word_end": b}
            for a, b in zip(cuts, cuts[1:])]


def caption_groups(words, segments, spans=()):
    """Partition the timed words within each shot into readable two-to-four word phrases."""
    texts = [w["text"] for w in words]
    groups = []
    for scene in segments:
        start, stop = scene["word_start"], scene["word_end"]
        # A selected phrase ends its card and shares it with at least one lead-in
        # word. Optimize for speech and width only after honoring that layout.
        accents = [(first, last) for first, last in spans if start <= first < last <= stop]
        costs = {stop: (0, 0, stop)}
        for a in range(stop-1, start-1, -1):
            options = []
            for b in range(a+1, min(stop, a+4)+1):
                length = len(" ".join(texts[a:b]))
                seconds = words[b-1]["end"] - words[a]["start"]
                score = 80 if b == a+1 else abs(3 - (b-a))
                score += max(0, length-19) * 2 + max(0, 0.58-seconds) * 24
                score += 25 * (normalized(texts[b-1]) in FUNCTION_WORDS | {"this", "that", "these", "your", "when", "while", "before", "after", "because", "until", "every", "its", "their", "our"})
                score += 10 * sum(t.endswith((".", "?", "!")) for t in texts[a:b-1])
                misses = sum(b != last or (a == first and a > start)
                             for first, last in accents if a <= first < b)
                options.append((costs[b][0] + misses, costs[b][1] + score + boundary_cost(texts, b), b))
            costs[a] = min(options)
        a = start
        while a < stop:
            b = costs[a][2]
            groups.append({"text": " ".join(texts[a:b]), "start": words[a]["start"],
                           "end": words[b-1]["end"], "word_start": a, "word_end": b})
            a = b
    return groups


def scene_frame_counts(text, words, duration, fps, total_seconds=30, count=6, segments=None):
    """Convert the same word boundaries to frames on the fitted audio timeline."""
    total = round(total_seconds * fps)
    segments = segments or scene_segments(text, count)
    count = len(segments)
    cuts = [0]
    for i, segment in enumerate(segments[1:], 1):
        index = segment["word_start"]
        if duration > 0 and 0 < index < len(words):
            frame = round(words[index]["start"] * fps)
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
        log(f"VOICE | eSpeak NG | category={category} | {voice} | 195 WPM / pitch 55")
        lib.espeak_SetParameter(1, 195, 0)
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


def alignment_times(words, boundaries, path, duration):
    """Map the first 20 ms audio step for each text token back to the original script."""
    first = {}
    for token, step in path:
        first.setdefault(int(token), min(duration, max(0., int(step) * .02)))
    # Keep Piper's estimate for a missing or degenerate alignment. Never replace script text.
    anchors = [first.get(idx) for idx in boundaries]
    if not words or len(anchors) != len(words) + 1:
        return words, "tts"
    valid = {0: 0., len(words): duration}
    for i in range(1, len(words)):
        point = anchors[i]
        if point is not None and abs(point - words[i]["start"]) < 1.0:
            prev = max(k for k in valid if k < i)
            if valid[prev] + .04 * (i-prev) <= point <= duration - .04 * (len(words)-i):
                valid[i] = point
    if len(valid) <= 2:
        return words, "tts"
    cuts = [0.] * (len(words)+1)
    indices = sorted(valid)
    for a, b in zip(indices, indices[1:]):
        old_start, old_end = words[a]["start"], words[b-1]["end"]
        for i in range(a, b):
            weight = ((words[i]["start"] - old_start) / (old_end - old_start)
                      if old_end > old_start else (i-a)/(b-a))
            cuts[i] = valid[a] + (valid[b] - valid[a]) * weight
    cuts[-1] = duration
    result = [dict(w, start=cuts[i], end=cuts[i+1]) for i, w in enumerate(words)]
    return result, "whisper_forced" if len(valid) == len(cuts) else "whisper_partial"


def force_align(wav, words, duration):
    """Align the known Piper script with English Whisper, then release its model."""
    import numpy as np
    import ctranslate2
    from faster_whisper import WhisperModel
    from faster_whisper.audio import decode_audio
    from faster_whisper.tokenizer import Tokenizer

    model = None
    tokenizer = None
    audio = None
    try:
        log("ENGINE | loading | Whisper tiny.en | CPU int8")
        model = WhisperModel("tiny.en", device="cpu", compute_type="int8", cpu_threads=4)
        tokenizer = Tokenizer(model.hf_tokenizer, multilingual=False)
        audio = decode_audio(str(wav), sampling_rate=16000)
        aligned, sources = [], []
        start = 0
        while start < len(words):
            stop = start + 1
            t0 = words[start]["start"]
            while stop < len(words) and words[stop]["end"] - t0 < 29:
                stop += 1
            t1 = min(words[stop-1]["end"], duration)
            group = [dict(w, start=w["start"]-t0, end=w["end"]-t0) for w in words[start:stop]]
            samples = audio[round(t0*16000):round(t1*16000)]
            mel = model.feature_extractor(samples)[:, :3000]
            if mel.shape[1] < 3000:
                mel = np.pad(mel, ((0, 0), (0, 3000-mel.shape[1])), constant_values=mel.min())
            features = ctranslate2.StorageView.from_array(np.ascontiguousarray(mel[None], dtype=np.float32))
            tokens, boundaries = [], [0]
            for word in group:
                tokens.extend(tokenizer.encode(" " + word["text"]))
                boundaries.append(len(tokens))
            result = model.model.align(features, tokenizer.sot_sequence, [tokens], min(3000, len(samples)//160))[0]
            timed, source = alignment_times(group, boundaries, result.alignments, t1-t0)
            aligned.extend(dict(w, start=w["start"]+t0, end=w["end"]+t0) for w in timed)
            sources.append(source)
            start = stop
        return aligned, sources[0] if len(set(sources)) == 1 else "whisper_partial"
    finally:
        if tokenizer is not None:
            del tokenizer
        if audio is not None:
            del audio
        if model is not None:
            del model
        gc.collect()
        log("ENGINE | Whisper released | alignment stage complete")


def prepare_speech(narration, output, category=None, target_seconds=None, playback_speed=1.0):
    """Persist speech and word timestamps before image/video rendering."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    wav = output / "speech.wav"
    from .progress import artifact_read, artifact_write
    timing = artifact_read("speech_timing.json", {})
    if wav.exists() and timing:
        try:
            data = timing
            if (data.get("voice_version") == "piper-v3-natural" and data["narration"] == narration
                    and str(data["category"]) == str(category)
                    and data.get("target_seconds") == target_seconds
                    and data.get("playback_speed", 1.0) == playback_speed):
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
    if duration > 0 and (target_seconds is not None or playback_speed != 1.0):
        tempo = (duration / float(target_seconds)) if target_seconds is not None else float(playback_speed)
        fitted_duration = float(target_seconds) if target_seconds is not None else duration / tempo
        if not 0.90 <= tempo <= 1.10:
            raise RuntimeError(
                f'Speech duration differs too far from the 15-second target for natural pacing: '
                f'{duration:.2f}s requires atempo={tempo:.3f}; revise narration instead of accelerating or slowing unnaturally'
            )
        fitted = wav.with_name(wav.stem + '.timed.wav')
        audio_filter = (f'atempo={tempo:.8f},apad,atrim=duration={fitted_duration:.6f}'
                        if target_seconds is not None else f'atempo={tempo:.8f}')
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', str(wav),
                        '-af', audio_filter, str(fitted)], check=True)
        fitted.replace(wav)
        factor = fitted_duration / duration
        words = [dict(word, start=word['start'] * factor, end=word['end'] * factor) for word in words]
        log('AUDIO | duration fit | ' + format(duration, '.2f') + 's -> ' + format(fitted_duration, '.2f') + 's | atempo=' + format(tempo, '.3f') + 'x')
        duration = fitted_duration
    timing_source = 'tts'
    if engine == "piper" and os.environ.get("SHORTS_ALIGN_WORDS") == "1":
        try:
            words, timing_source = force_align(wav, words, duration)
        except Exception as exc:
            log(f"WARN | Whisper alignment unavailable ({type(exc).__name__}), using TTS timing")
        log("ALIGNMENT | " + timing_source)
    artifact_write("speech_timing.json", {"timing_source": timing_source, "voice_version": "piper-v3-natural", "engine": engine, "narration": narration, "category": category, "duration": duration, "target_seconds": target_seconds, "playback_speed": playback_speed, "words": words}, inputs={"narration": narration, "category": category, "target_seconds": target_seconds, "playback_speed": playback_speed})
    log(f"AUDIO | ready | {duration:.2f}s | {len(words)} words")
    return wav, words, duration
