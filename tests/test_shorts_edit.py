import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from shorts.creative_video import direct_shots
from shorts.images import shot_prompt
from shorts.timing import scene_segments, scene_frame_counts, word_times, caption_groups
from shorts.render import phrase_captions, camera
from shorts.mix import loudness, mix_tracks
from shorts.music import create_bed
from shorts.effects import create_effects


class EditTests(unittest.TestCase):
    narration = ("What is that red glow in the forest? The path leads to a bridge. "
                 "The player checks for traps. A red clock suddenly starts ticking. "
                 "Fans wonder if December 27 is a clue. The hands begin moving backwards.")

    def test_timeline(self):
        segments = scene_segments(self.narration)
        words = word_times(self.narration, [], 15)
        self.assertTrue(all(s["text"].endswith((".", "?")) for s in segments))
        groups = caption_groups(words, segments)
        self.assertEqual(" ".join(g["text"] for g in groups), self.narration)
        self.assertTrue(all(2 <= len(g["text"].split()) <= 4 for g in groups))
        self.assertEqual(sum(scene_frame_counts(self.narration, words, 15, 24, 15)), 360)
        self.assertEqual(len({camera(i, 60) for i in range(6)}), 6)
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "phrases.ass"
            phrase_captions(path, words, segments)
            self.assertNotIn("NARRATOR", path.read_text())

    def test_portrait_grid_changes_only_for_four_step_euler(self):
        from shorts.images import portrait_options
        class EulerDiscreteScheduler:
            pass
        pipe = SimpleNamespace(scheduler=EulerDiscreteScheduler())
        self.assertEqual(portrait_options(pipe, 720, 1280, 4, None), dict(width=720, height=1280))
        with patch.dict("os.environ", {"SD_PROGRESSIVE_GRID": "1"}):
            grid = portrait_options(pipe, 720, 1280, 4, None)
        self.assertEqual((grid["width"], grid["height"]), (360, 640))
        self.assertTrue(callable(grid["callback_on_step_end"]))
        for w, h, steps in [(576, 1024, 4), (720, 1280, 6), (792, 1408, 4)]:
            self.assertEqual(portrait_options(pipe, w, h, steps, None), dict(width=w, height=h))
        pipe.scheduler = object()
        self.assertEqual(portrait_options(pipe, 720, 1280, 4, None), dict(width=720, height=1280))

    def test_progressive_euler_preserves_signal_and_uses_only_fresh_noise(self):
        from shorts.images import grow_state
        ops = SimpleNamespace(interpolate=lambda value, **kw: value)
        for clean, noise in [(9.0, 0.0), (3.5, 1.25), (-2.0, -1.0)]:
            before, after = clean + 4 * noise, clean + 1.5 * noise
            for fresh in (-0.3, 0.0, 1.0):
                state = grow_state(before, after, 4.0, 1.5, fresh, ops)
                self.assertAlmostEqual(state, clean + 1.5 * fresh)

    def test_native_portrait_and_sharpening(self):
        from shorts.images import finish_portrait
        from PIL import Image, ImageDraw, ImageFilter, ImageChops
        image = Image.new("RGB", (720, 1280), "#707070")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 10, 1279), fill="red")
        draw.rectangle((709, 0, 719, 1279), fill="blue")
        draw.line((300, 0, 300, 1280), fill="#a8a8a8", width=2)
        result = finish_portrait(image)
        enlarged = image.resize((1080, 1920), Image.Resampling.LANCZOS)
        self.assertEqual(result.size, (1080, 1920))
        self.assertEqual(result.getpixel((0, 0)), (255, 0, 0))
        self.assertEqual(result.getpixel((1079, 1919)), (0, 0, 255))
        expected = enlarged.filter(ImageFilter.UnsharpMask(radius=1.5, percent=85, threshold=4))
        self.assertIsNone(ImageChops.difference(expected, result).getbbox())
        self.assertIsNotNone(ImageChops.difference(enlarged, result).getbbox())

    def test_mix(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            bed, speech = root / "music.wav", root / "pulse.wav"
            create_bed(bed, 24, 3)
            create_effects(speech, [12] * 6, 24, 3)
            master = mix_tracks(speech, bed, speech, root, 3)
            self.assertTrue(-19 < loudness(master) < -10)


if __name__ == "__main__":
    unittest.main()
