"""Measure both stereo stems and set the balance after speech ducking."""
import re
import subprocess

from .progress import audit, log


def loudness(path):
    report = subprocess.run(
        ["ffmpeg", "-hide_banner", "-nostats", "-i", str(path), "-vn", "-af",
         "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True, check=True
    ).stderr.rsplit("Summary:", 1)[-1]
    match = re.search(r"I:\s+(-?\d+(?:\.\d+)?) LUFS", report)
    if not match or float(match[1]) <= -65:
        raise RuntimeError(f"Missing or silent audio in {path.name}")
    return float(match[1])


def mix_tracks(voice, music, effects, directory, duration):
    """Create a stereo master with a measurable music stem, even on quiet synth presets."""
    def ffmpeg(*args):
        subprocess.run(["ffmpeg", "-nostdin", "-y", "-loglevel", "error", "-filter_threads", "4", *map(str, args)],
                       check=True)

    stereo = directory / "stereo.wav"
    ducked = directory / "under_voice.wav"
    master = directory / "master.wav"
    ffmpeg("-i", voice, "-af", "aresample=48000,pan=stereo|c0=c0|c1=c0",
           "-c:a", "pcm_f32le", stereo)
    voice_gain = -15.5 - loudness(stereo)
    # Slow release avoids pumping between syllables. Keep the music audible during speech.
    ffmpeg("-i", music, "-i", stereo, "-filter_complex",
           f"[1:a]volume={voice_gain:.2f}dB[key];"
           "[0:a]aresample=48000,aformat=channel_layouts=stereo[bg];"
           "[bg][key]sidechaincompress=threshold=0.07:ratio=1.6:attack=35:release=360:mix=0.8",
           "-c:a", "pcm_f32le", ducked)
    music_gain = -23.5 - loudness(ducked)
    ffmpeg("-i", stereo, "-i", ducked, "-i", effects, "-filter_complex",
           f"[0:a]volume={voice_gain:.2f}dB[v];[1:a]volume={music_gain:.2f}dB[m];"
           "[2:a]aresample=48000,pan=stereo|c0=c0|c1=c0,volume=0.24[fx];"
           "[v][m][fx]amix=inputs=3:duration=first:normalize=0,"
           "aresample=96000,alimiter=limit=0.81:level=0:attack=5:release=90:latency=1,"
           "aresample=48000", "-t", f"{duration:.6f}", "-c:a", "pcm_s24le", master)
    level = loudness(master)
    audit("audio_mix", speech_target_lufs=-15.5, ducked_music_target_lufs=-23.5,
          voice_gain_db=round(voice_gain, 2), music_gain_db=round(music_gain, 2),
          master_lufs=level)
    log(f"MIX | voice -15.5 LUFS | music -23.5 LUFS | master {level:.1f} LUFS")
    return master
