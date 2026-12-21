"""Generate an original instrumental bed for the narration."""
from array import array
import math
import sys
import wave


def create_bed(path, category, duration=30, rate=22050):
    # MIDI notes, alternating warm major and minor voicings.
    chords = [(48, 55, 59, 64), (45, 52, 55, 60),
              (41, 48, 55, 60), (43, 50, 57, 59)]
    calm = str(category) in {"1", "19", "22", "29"}
    bpm = 82 if calm else 100
    beat = 60 / bpm
    count = int(duration * rate)
    left, right = array("f", [0.0]) * count, array("f", [0.0]) * count
    tau = 2 * math.pi

    def note(midi, start, length, gain, pan, pluck):
        frequency = 440 * 2 ** ((midi - 69) / 12)
        first = max(0, int(start * rate))
        last = min(count, int((start + length) * rate))
        lg, rg = gain * math.sqrt(1 - pan), gain * math.sqrt(pan)
        for n in range(first, last):
            t = (n - first) / rate
            if pluck:
                envelope = min(1, t / 0.008) * math.exp(-3.8 * t / length)
                envelope *= min(1, max(0, (length - t) / 0.06))
                phase = tau * frequency * t
                sample = (math.sin(phase) + 0.24 * math.sin(2 * phase)
                          + 0.08 * math.sin(3 * phase)) * envelope
            else:
                envelope = min(1, t / 0.22, max(0, (length - t) / 0.35))
                phase = tau * frequency * t
                sample = (math.sin(phase) + 0.18 * math.sin(2 * phase)) * envelope
            left[n] += sample * lg
            right[n] += sample * rg

    bar = 4 * beat
    for index in range(math.ceil(duration / bar)):
        start = index * bar
        chord = chords[index % len(chords)]
        for k, pitch in enumerate(chord[1:]):
            note(pitch, start, bar, 0.025, 0.38 + k * 0.12, False)
        note(chord[0], start, bar * 0.85, 0.055, 0.5, True)
        for k in range(8):
            pitch = chord[1 + ((k + index % 2) % 3)] + (12 if k == 6 else 0)
            note(pitch, start + k * beat / 2, beat * 0.85,
                 0.038 if k % 2 == 0 else 0.025, 0.3 if k % 2 else 0.7, True)

        # A short, syncopated upper voice carries the tune on small speakers.
        motif = ((0, 2), (1.5, 3), (2, 2), (3.25, 1)) if index % 2 == 0 else ((0.5, 1), (1, 2), (2.5, 3))
        for offset, degree in motif:
            note(chord[degree] + 12, start + offset * beat, 1.25 * beat, 0.058, 0.5, True)
        if not calm:
            for offset in (0, 2, 3.5):
                begin = int((start + offset * beat) * rate)
                for n in range(begin, min(begin + int(rate * 0.26), count)):
                    t = (n - begin) / rate
                    drum = 0.073 * math.exp(-18 * t) * math.sin(tau * (64*t + 3*(1-math.exp(-48*t))))
                    left[n] += drum
                    right[n] += drum

    samples = array("h")
    for n in range(count):
        t = n / rate
        fade = min(1, t / 0.09, max(0, (duration - t) / 0.65))
        for value in (left[n], right[n]):
            samples.append(int(max(-1, min(1, value * fade)) * 32767))
    if sys.byteorder != "little":
        samples.byteswap()
    with wave.open(str(path), "wb") as output:
        output.setnchannels(2)
        output.setsampwidth(2)
        output.setframerate(rate)
        output.writeframes(samples.tobytes())
