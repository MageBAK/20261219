"""Create subtle, original transition effects on the video timeline."""
from array import array
import math
import random
import sys
import wave


def create_effects(path, frame_counts, fps, duration, rate=22050):
    count = max(1, round(duration * rate))
    samples = array("f", [0.0]) * count
    randomizer = random.Random(42)
    cursor = 0
    for index, frames in enumerate(frame_counts):
        start = round(cursor / fps * rate)
        cursor += frames
        length = min(round(rate * (0.16 if index == 0 else 0.28)), count - start)
        low = 0.0
        for n in range(max(0, length)):
            t = n / rate
            phase = n / max(1, length - 1)
            envelope = math.sin(math.pi * phase) ** 2
            noise = randomizer.uniform(-1, 1)
            low += 0.14 * (noise - low)
            sweep = math.sin(2 * math.pi * (380 * t + 650 * t * t))
            samples[start + n] += 0.22 * envelope * (0.65 * low + 0.25 * sweep)
    pcm = array("h", (int(max(-1, min(1, value)) * 32767) for value in samples))
    if sys.byteorder != "little":
        pcm.byteswap()
    with wave.open(str(path), "wb") as output:
        output.setnchannels(1)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(pcm.tobytes())
